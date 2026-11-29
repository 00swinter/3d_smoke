import apronShader from "./apron.wgsl?raw";
import sparseMapSource from "./sparse.wgsl?raw";

// Keep these in step with the literals in sparse.wgsl.
export const VIRTUAL_RESOLUTION = 512;
export const BRICK_CORE = 8;
export const PAGE_RESOLUTION = VIRTUAL_RESOLUTION / BRICK_CORE;
export const BRICK_PADDED = 10;
export const POOL_SLOTS = 16;
export const BRICK_CAPACITY = POOL_SLOTS ** 3;
export const POOL_RESOLUTION = POOL_SLOTS * BRICK_PADDED;
export const EMPTY_BRICK = 0xffffffff;

export { sparseMapSource };

export type PoolPair = {
  a: GPUTexture;
  b: GPUTexture;
};

export type SparseDomain = {
  pageTable: GPUTexture;
  velocityPool: PoolPair;
  scalarsPool: PoolPair;
  freeBricksBuffer: GPUBuffer;
  activeBricksBuffer: GPUBuffer;
  brickCoordBuffer: GPUBuffer;
  indirectArgsBuffer: GPUBuffer;
};

// Module scope keeps the textures alive. Dropping the last JS reference destroys them.
let domain: SparseDomain | undefined;
let recordAprons: ((encoder: GPUCommandEncoder, pool: GPUTexture) => void) | undefined;

export const sparseDomain = (): SparseDomain => {
  if (!domain) throw new Error("Sparse domain is not allocated.");
  return domain;
};

export const dispatchUpdateAprons = (encoder: GPUCommandEncoder, pool: GPUTexture) => {
  if (!recordAprons) throw new Error("Apron pass is not ready.");
  recordAprons(encoder, pool);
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
  // 64 texels * 4 bytes is exactly the 256-byte writeTexture row alignment.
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

  // Header word is free_count. The stack underneath is every brick id, so the pool starts fully free.
  const freeBricksBuffer = device.createBuffer({
    label: "freeBricksBuffer",
    size: Uint32Array.BYTES_PER_ELEMENT * (1 + BRICK_CAPACITY),
    usage: GPUBufferUsage.STORAGE,
    mappedAtCreation: true,
  });
  const freeData = new Uint32Array(freeBricksBuffer.getMappedRange());
  freeData[0] = BRICK_CAPACITY;
  for (let id = 0; id < BRICK_CAPACITY; id++) freeData[id + 1] = id;
  freeBricksBuffer.unmap();

  // Zeroed by the implementation. Nothing is active, and no page coordinate is live.
  const activeBricksBuffer = device.createBuffer({
    label: "activeBricksBuffer",
    size: Uint32Array.BYTES_PER_ELEMENT * BRICK_CAPACITY,
    usage: GPUBufferUsage.STORAGE,
  });
  const brickCoordBuffer = device.createBuffer({
    label: "brickCoordBuffer",
    size: 16 * BRICK_CAPACITY,
    usage: GPUBufferUsage.STORAGE,
  });
  const indirectArgsBuffer = device.createBuffer({
    label: "indirectArgsBuffer",
    size: 12,
    usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.pushErrorScope("validation");
  device.queue.writeBuffer(indirectArgsBuffer, 0, new Uint32Array([0, 1, 1]));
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
  const apronPipeline = device.createComputePipeline({
    label: "update_aprons",
    layout: "auto",
    compute: { module: apronModule, entryPoint: "update_aprons" },
  });
  const pipelineError = await device.popErrorScope();
  if (pipelineError) throw new Error(`updateAprons pipeline failed: ${pipelineError.message}`);

  const record = (encoder: GPUCommandEncoder, pool: GPUTexture) => {
    const pass = encoder.beginComputePass();
    pass.setPipeline(apronPipeline);
    pass.setBindGroup(0, device.createBindGroup({
      layout: apronPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: pageTable.createView() },
        { binding: 1, resource: { buffer: activeBricksBuffer } },
        { binding: 2, resource: { buffer: brickCoordBuffer } },
        { binding: 3, resource: pool.createView() },
      ],
    }));
    pass.dispatchWorkgroupsIndirect(indirectArgsBuffer, 0);
    pass.end();
  };

  const created: SparseDomain = {
    pageTable,
    velocityPool: { a: makePool("VelocityPool A"), b: makePool("VelocityPool B") },
    scalarsPool: { a: makePool("ScalarsPool A"), b: makePool("ScalarsPool B") },
    freeBricksBuffer,
    activeBricksBuffer,
    brickCoordBuffer,
    indirectArgsBuffer,
  };
  // activeCount is 0, so this only checks that the indirect apron dispatch is valid.
  device.pushErrorScope("validation");
  const encoder = device.createCommandEncoder();
  record(encoder, created.scalarsPool.a);
  device.queue.submit([encoder.finish()]);
  const dispatchError = await device.popErrorScope();
  if (dispatchError) throw new Error(`updateAprons dispatch failed: ${dispatchError.message}`);

  recordAprons = record;
  domain = created;
  return domain;
};
