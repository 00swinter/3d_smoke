import apronShader from "./apron.wgsl?raw";
import sparseBodySource from "./sparse.wgsl?raw";

// Sweet-spot 12 GB GPU configuration (single source of truth for TS + WGSL):
// - Virtual Grid: 512 × 512 × 512 (Δx = 0.02–0.05 m -> 10.2–25.6 m box)
// - Brick Size:   8 × 8 × 8 core (10³ padded with 1-voxel apron)
// - Page Table:   64 × 64 × 64 (r32uint, 1 MB)
// - Brick Pool:   32,768 bricks (32³ slots = 16.77M active voxels, 320³ rgba16float atlas)
export const VIRTUAL_RESOLUTION = 512;
export const BRICK_CORE = 8;
export const PAGE_RESOLUTION = VIRTUAL_RESOLUTION / BRICK_CORE;
export const BRICK_PADDED = 10;
export const POOL_SLOTS = 32;
export const BRICK_CAPACITY = POOL_SLOTS ** 3;
export const POOL_RESOLUTION = POOL_SLOTS * BRICK_PADDED;
export const VOXEL_SIZE_METERS = 0.04;
export const EMPTY_BRICK = 0xffffffff;

const sparseHeaderWgsl = `
const VIRTUAL_SIZE: i32 = ${VIRTUAL_RESOLUTION};
const VIRTUAL_SIZE_U: u32 = ${VIRTUAL_RESOLUTION}u;
const VIRTUAL_SIZE_F: f32 = ${VIRTUAL_RESOLUTION}.0;
const PAGE_RESOLUTION: i32 = ${PAGE_RESOLUTION};
const PAGE_RESOLUTION_U: u32 = ${PAGE_RESOLUTION}u;
const PAGE_RESOLUTION_F: f32 = ${PAGE_RESOLUTION}.0;
const POOL_SLOTS_U: u32 = ${POOL_SLOTS}u;
const BRICK_CAPACITY_U: u32 = ${BRICK_CAPACITY}u;
const POOL_SIZE_F: f32 = ${POOL_RESOLUTION}.0;
`;

export const sparseMapSource = `${sparseHeaderWgsl}\n${sparseBodySource}`;

export type PoolPair = {
  read: GPUTexture;
  write: GPUTexture;
};

export const swapPool = (pair: PoolPair) => {
  const prev = pair.read;
  pair.read = pair.write;
  pair.write = prev;
};

export type ApronKind = "scalar" | "velocity" | "pressure";

export type SparseDomain = {
  pageTable: GPUTexture;
  velocityPool: PoolPair;
  scalarsPool: PoolPair;
  pressurePool: PoolPair;
  scratchPool: GPUTexture;
  freeBricksBuffer: GPUBuffer;
  activeBricksBuffer: GPUBuffer;
  activeBricksScratchBuffer: GPUBuffer;
  brickCoordBuffer: GPUBuffer;
  pageClaimBuffer: GPUBuffer;
  dilateMasksBuffer: GPUBuffer;
  newBricksBuffer: GPUBuffer;
  indirectArgsBuffer: GPUBuffer;
  prevIndirectArgsBuffer: GPUBuffer;
  survivorIndirectArgsBuffer: GPUBuffer;
  newBrickIndirectArgsBuffer: GPUBuffer;
};

let domain: SparseDomain | undefined;
let recordAprons: ((
  encoder: GPUCommandEncoder,
  pool: GPUTexture,
  kind: ApronKind,
  timestampWrites?: GPUComputePassTimestampWrites,
) => void) | undefined;

export const sparseDomain = (): SparseDomain => {
  if (!domain) throw new Error("Sparse domain is not allocated.");
  return domain;
};

export const dispatchUpdateAprons = (
  encoder: GPUCommandEncoder,
  pool: GPUTexture,
  kind: ApronKind = "scalar",
  timestampWrites?: GPUComputePassTimestampWrites,
) => {
  if (!recordAprons) throw new Error("Apron pass is not ready.");
  recordAprons(encoder, pool, kind, timestampWrites);
};

export const createSparseDomain = async (device: GPUDevice): Promise<SparseDomain> => {
  if (domain) return domain;

  const pageTable = device.createTexture({
    label: "Page Table",
    size: [PAGE_RESOLUTION, PAGE_RESOLUTION, PAGE_RESOLUTION],
    dimension: "3d",
    format: "r32uint",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const pageData = new Uint32Array(PAGE_RESOLUTION ** 3);
  pageData.fill(EMPTY_BRICK);
  // 64 texels * 4 bytes is exactly WebGPU's 256-byte writeTexture row alignment.
  device.pushErrorScope("validation");
  device.queue.writeTexture(
    { texture: pageTable },
    pageData,
    { bytesPerRow: PAGE_RESOLUTION * 4, rowsPerImage: PAGE_RESOLUTION },
    [PAGE_RESOLUTION, PAGE_RESOLUTION, PAGE_RESOLUTION],
  );
  const writeError = await device.popErrorScope();
  if (writeError) throw new Error(`Page table init failed: ${writeError.message}`);

  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
  const makePool = (label: string) => device.createTexture({
    label,
    size: [POOL_RESOLUTION, POOL_RESOLUTION, POOL_RESOLUTION],
    dimension: "3d",
    format: "rgba16float",
    usage,
  });

  const mapModule = device.createShaderModule({ label: "sparse map", code: sparseMapSource });
  const info = await mapModule.getCompilationInfo();
  const errors = info.messages.filter((message) => message.type === "error");
  if (errors.length > 0) {
    throw new Error(errors.map((message) => `sparse map: ${message.lineNum}:${message.linePos} ${message.message}`).join("\n"));
  }

  // 4-word header (free_count, available, claim_index, pad0) + BRICK_CAPACITY brick ids.
  const freeBricksBuffer = device.createBuffer({
    label: "freeBricksBuffer",
    size: Uint32Array.BYTES_PER_ELEMENT * (4 + BRICK_CAPACITY),
    usage: GPUBufferUsage.STORAGE,
    mappedAtCreation: true,
  });
  const freeData = new Uint32Array(freeBricksBuffer.getMappedRange());
  freeData[0] = BRICK_CAPACITY;
  freeData[1] = BRICK_CAPACITY;
  freeData[2] = 0;
  freeData[3] = 0;
  for (let id = 0; id < BRICK_CAPACITY; id++) freeData[id + 4] = id;
  freeBricksBuffer.unmap();

  const activeBricksBuffer = device.createBuffer({
    label: "activeBricksBuffer",
    size: Uint32Array.BYTES_PER_ELEMENT * BRICK_CAPACITY,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const activeBricksScratchBuffer = device.createBuffer({
    label: "activeBricksScratchBuffer",
    size: Uint32Array.BYTES_PER_ELEMENT * BRICK_CAPACITY,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const brickCoordBuffer = device.createBuffer({
    label: "brickCoordBuffer",
    size: 16 * BRICK_CAPACITY,
    usage: GPUBufferUsage.STORAGE,
  });
  const pageClaimBuffer = device.createBuffer({
    label: "pageClaimBuffer",
    size: Uint32Array.BYTES_PER_ELEMENT * PAGE_RESOLUTION ** 3,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const dilateMasksBuffer = device.createBuffer({
    label: "dilateMasksBuffer",
    size: Uint32Array.BYTES_PER_ELEMENT * BRICK_CAPACITY,
    usage: GPUBufferUsage.STORAGE,
  });
  const newBricksBuffer = device.createBuffer({
    label: "newBricksBuffer",
    size: Uint32Array.BYTES_PER_ELEMENT * (4 + BRICK_CAPACITY),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  device.queue.writeBuffer(newBricksBuffer, 0, new Uint32Array([0, 1, 1, 0]));

  const makeIndirectBuffer = (label: string) => {
    const buf = device.createBuffer({
      label,
      size: 12,
      usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    device.queue.writeBuffer(buf, 0, new Uint32Array([0, 1, 1]));
    return buf;
  };

  device.pushErrorScope("validation");
  const indirectArgsBuffer = makeIndirectBuffer("indirectArgsBuffer");
  const prevIndirectArgsBuffer = makeIndirectBuffer("prevIndirectArgsBuffer");
  const survivorIndirectArgsBuffer = makeIndirectBuffer("survivorIndirectArgsBuffer");
  const newBrickIndirectArgsBuffer = makeIndirectBuffer("newBrickIndirectArgsBuffer");
  const indirectError = await device.popErrorScope();
  if (indirectError) throw new Error(`Indirect args init failed: ${indirectError.message}`);

  const apronModule = device.createShaderModule({
    label: "update_aprons",
    code: `${sparseMapSource}\n${apronShader}`,
  });
  const apronInfo = await apronModule.getCompilationInfo();
  const apronErrors = apronInfo.messages.filter((message) => message.type === "error");
  if (apronErrors.length > 0) {
    throw new Error(apronErrors.map((message) => `update_aprons: ${message.lineNum}:${message.linePos} ${message.message}`).join("\n"));
  }

  device.pushErrorScope("validation");
  const apronPipelines: Record<ApronKind, GPUComputePipeline> = {
    scalar: device.createComputePipeline({
      label: "update_aprons_scalar",
      layout: "auto",
      compute: { module: apronModule, entryPoint: "update_aprons_scalar" },
    }),
    velocity: device.createComputePipeline({
      label: "update_aprons_velocity",
      layout: "auto",
      compute: { module: apronModule, entryPoint: "update_aprons_velocity" },
    }),
    pressure: device.createComputePipeline({
      label: "update_aprons_pressure",
      layout: "auto",
      compute: { module: apronModule, entryPoint: "update_aprons_pressure" },
    }),
  };
  const pipelineError = await device.popErrorScope();
  if (pipelineError) throw new Error(`updateAprons pipeline failed: ${pipelineError.message}`);

  const pageTableView = pageTable.createView();
  const record = (
    encoder: GPUCommandEncoder,
    pool: GPUTexture,
    kind: ApronKind,
    timestampWrites?: GPUComputePassTimestampWrites,
  ) => {
    const pipeline = apronPipelines[kind];
    const pass = encoder.beginComputePass(timestampWrites ? { timestampWrites } : undefined);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: pageTableView },
        { binding: 1, resource: { buffer: activeBricksBuffer } },
        { binding: 2, resource: { buffer: brickCoordBuffer } },
        { binding: 3, resource: pool.createView() },
      ],
    }));
    pass.dispatchWorkgroupsIndirect(indirectArgsBuffer, 0);
    pass.end();
  };

  device.pushErrorScope("out-of-memory");
  device.pushErrorScope("validation");
  const created: SparseDomain = {
    pageTable,
    velocityPool: { read: makePool("VelocityPool A"), write: makePool("VelocityPool B") },
    scalarsPool: { read: makePool("ScalarsPool A"), write: makePool("ScalarsPool B") },
    pressurePool: { read: makePool("PressurePool A"), write: makePool("PressurePool B") },
    scratchPool: makePool("ScratchPool"),
    freeBricksBuffer,
    activeBricksBuffer,
    activeBricksScratchBuffer,
    brickCoordBuffer,
    pageClaimBuffer,
    dilateMasksBuffer,
    newBricksBuffer,
    indirectArgsBuffer,
    prevIndirectArgsBuffer,
    survivorIndirectArgsBuffer,
    newBrickIndirectArgsBuffer,
  };
  const poolValErr = await device.popErrorScope();
  const poolOomErr = await device.popErrorScope();
  if (poolValErr) throw new Error(`Brick pool validation failed: ${poolValErr.message}`);
  if (poolOomErr) throw new Error(`Brick pool out of GPU memory (${POOL_RESOLUTION}³ × 7): ${poolOomErr.message}`);

  device.pushErrorScope("validation");
  const encoder = device.createCommandEncoder();
  record(encoder, created.scalarsPool.read, "scalar");
  record(encoder, created.velocityPool.read, "velocity");
  record(encoder, created.pressurePool.read, "pressure");
  device.queue.submit([encoder.finish()]);
  const dispatchError = await device.popErrorScope();
  if (dispatchError) throw new Error(`updateAprons dispatch failed: ${dispatchError.message}`);

  recordAprons = record;
  domain = created;
  return domain;
};
