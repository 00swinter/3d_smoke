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

export const sparseDomain = (): SparseDomain => {
  if (!domain) throw new Error("Sparse domain is not allocated.");
  return domain;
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

  domain = {
    pageTable,
    velocityPool: { a: makePool("VelocityPool A"), b: makePool("VelocityPool B") },
    scalarsPool: { a: makePool("ScalarsPool A"), b: makePool("ScalarsPool B") },
    freeBricksBuffer,
    activeBricksBuffer,
    brickCoordBuffer,
    indirectArgsBuffer,
  };
  return domain;
};
