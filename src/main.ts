import advectShader from "./advect.wgsl?raw";
import boundaryShader from "./boundary.wgsl?raw";
import bricksShader from "./bricks.wgsl?raw";
import clearShader from "./clear.wgsl?raw";
import divergenceShader from "./divergence.wgsl?raw";
import emitShader from "./emit.wgsl?raw";
import gradientShader from "./gradient.wgsl?raw";
import jacobiShader from "./jacobi.wgsl?raw";
import presentShader from "./present.wgsl?raw";
import prolongateShader from "./prolongate.wgsl?raw";
import residualShader from "./residual.wgsl?raw";
import restrictShader from "./restrict.wgsl?raw";
import shadowShader from "./shadow.wgsl?raw";
import temporalShader from "./temporal.wgsl?raw";
import turbulenceShader from "./turbulence.wgsl?raw";

const SMOOTH_STEPS = 4;
const COARSE_STEPS = 20;
// Matches DT in advect.wgsl. Forces and the noise clock advance by one fluid step per frame.
const DT = 0.5;
// Cursor velocity is this many times its speed on the view plane. Above 1 throws past the brush.
const INJECT_GAIN = 2;
// Peak density added per voxel/time of cursor speed. A still cursor adds nothing.
const DOSE_PER_SPEED = 0.5;
const DOSE_CAP = 1.25;
// One full trip around the hue wheel every half second.
const HUE_TURNS_PER_SEC = 0.8;
const INJECT_SATURATION = 0.92;
// History weight for the temporal upsample. 0 on the first frame after a resize.
const HISTORY_MIX = 0.85;

const hsvToRgb = (hue: number, saturation: number, value: number): [number, number, number] => {
  const wrapped = ((hue % 1) + 1) % 1;
  const sector = wrapped * 6;
  const index = Math.floor(sector) % 6;
  const fraction = sector - Math.floor(sector);
  const p = value * (1 - saturation);
  const q = value * (1 - fraction * saturation);
  const t = value * (1 - (1 - fraction) * saturation);
  if (index === 0) return [value, t, p];
  if (index === 1) return [q, value, p];
  if (index === 2) return [p, value, t];
  if (index === 3) return [p, q, value];
  if (index === 4) return [t, p, value];
  return [value, p, q];
};

const canvas = document.querySelector("canvas");
const stats = document.querySelector("#stats");
const radiusInput = document.querySelector<HTMLInputElement>("#radius");
const radiusLabel = document.querySelector("#radius-label");
const confineInput = document.querySelector<HTMLInputElement>("#confine");
const confineLabel = document.querySelector("#confine-label");
const curlInput = document.querySelector<HTMLInputElement>("#curl");
const curlLabel = document.querySelector("#curl-label");
const buoyancyInput = document.querySelector<HTMLInputElement>("#buoyancy");
const buoyancyLabel = document.querySelector("#buoyancy-label");
const modeLabel = document.querySelector("#mode");
const resolutionRoot = document.querySelector("#resolution");
const resolutionLabel = document.querySelector("#resolution-label");
const resolutionError = document.querySelector("#resolution-error");
if (!canvas || !stats || !radiusInput || !radiusLabel || !confineInput || !confineLabel || !curlInput || !curlLabel || !buoyancyInput || !buoyancyLabel || !modeLabel || !resolutionRoot || !resolutionLabel || !resolutionError) {
  throw new Error("Missing canvas, #stats, #radius, #confine, #curl, #buoyancy, #mode, or #resolution.");
}

const MODE_NAMES = ["density", "velocity", "pressure"];
let mode = 1;
let paused = false;
const showMode = () => {
  modeLabel.textContent = `${mode} ${MODE_NAMES[mode - 1]}${paused ? "  paused" : ""}`;
};
showMode();
window.addEventListener("keydown", (event) => {
  if (event.code === "Space") {
    event.preventDefault();
    if (event.repeat) return;
    paused = !paused;
    showMode();
    return;
  }
  if (event.key !== "1" && event.key !== "2" && event.key !== "3") return;
  mode = Number(event.key);
  showMode();
});

type Slot = 0 | 1;
const flip = (slot: Slot): Slot => slot === 0 ? 1 : 0;

type Tex = { texture: GPUTexture; view: GPUTextureView };
type Cleared = Tex & { clear: GPUBindGroup };
type Pair = { readIndex: Slot; items: [Cleared, Cleared] };
type CoarseLevel = {
  size: number;
  pressure: Pair;
  rhs: Tex;
  jacobi: [GPUBindGroup, GPUBindGroup];
  residual: [GPUBindGroup, GPUBindGroup];
};
type Link = {
  restrict: [GPUBindGroup, GPUBindGroup];
  prolongate: [[GPUBindGroup, GPUBindGroup], [GPUBindGroup, GPUBindGroup]];
};
type BrickSet = {
  dim: number;
  count: number;
  mask: GPUBuffer;
  dilated: GPUBuffer;
  list: GPUBuffer;
  counter: GPUBuffer;
  indirect: GPUBuffer;
  params: GPUBuffer;
  mark: [GPUBindGroup, GPUBindGroup];
  dilate: GPUBindGroup;
  compact: GPUBindGroup;
  indirectGroup: GPUBindGroup;
};
type Fields = {
  velocitySize: number;
  scalarSize: number;
  shadowSize: number;
  occDim: number;
  textures: GPUTexture[];
  buffers: GPUBuffer[];
  scalars: Pair;
  velocity: Pair;
  pressure: Pair;
  scalarHat: Cleared;
  velocityHat: Cleared;
  shadow: Tex;
  shadowGroup: [GPUBindGroup, GPUBindGroup];
  coarse: CoarseLevel[];
  links: Link[];
  scalarBricks: BrickSet;
  velocityBricks: BrickSet;
  occupancy: { source: GPUBuffer; dilated: GPUBuffer; dilate: GPUBindGroup };
  advectScalar: [[GPUBindGroup, GPUBindGroup], [GPUBindGroup, GPUBindGroup]];
  advectVelocity: [GPUBindGroup, GPUBindGroup];
  maccormack: [[GPUBindGroup, GPUBindGroup], [GPUBindGroup, GPUBindGroup]];
  vorticity: [GPUBindGroup, GPUBindGroup];
  confine: [[GPUBindGroup, GPUBindGroup], [GPUBindGroup, GPUBindGroup]];
  emitScalar: [GPUBindGroup, GPUBindGroup];
  emitVelocity: [GPUBindGroup, GPUBindGroup];
  boundary: [GPUBindGroup, GPUBindGroup];
  divergence: [GPUBindGroup, GPUBindGroup];
  subtract: [[GPUBindGroup, GPUBindGroup], [GPUBindGroup, GPUBindGroup]];
  jacobiFine: [[GPUBindGroup, GPUBindGroup], [GPUBindGroup, GPUBindGroup]];
  residualFine: [[GPUBindGroup, GPUBindGroup], [GPUBindGroup, GPUBindGroup]];
  group1: {
    advectScalar: GPUBindGroup;
    advectVelocity: GPUBindGroup;
    maccormack: GPUBindGroup;
    vorticity: GPUBindGroup;
    confine: GPUBindGroup;
    emitScalar: GPUBindGroup;
    emitVelocity: GPUBindGroup;
    boundary: GPUBindGroup;
    divergence: GPUBindGroup;
    subtract: GPUBindGroup;
    jacobi: GPUBindGroup;
  };
};

try {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error("WebGPU is not available.");
  const device = await adapter.requestDevice();
  if (!device) throw new Error("WebGPU is not available.");
  const limits = device.limits;
  if (limits.maxComputeInvocationsPerWorkgroup < 256 || limits.maxComputeWorkgroupSizeX < 8 || limits.maxComputeWorkgroupSizeY < 8 || limits.maxComputeWorkgroupSizeZ < 4) {
    throw new Error("This GPU cannot run compute workgroups of 8×8×4.");
  }
  device.addEventListener("uncapturederror", (event) => console.error(event.error));

  const context = canvas.getContext("webgpu");
  if (!context) throw new Error("Could not create a WebGPU context.");
  context.configure({
    device,
    format: "rgba8unorm",
    alphaMode: "opaque",
    usage: GPUTextureUsage.STORAGE_BINDING,
  });

  const swap = (pair: Pair) => {
    pair.readIndex = flip(pair.readIndex);
  };

  const compile = async (code: string, label: string) => {
    const module = device.createShaderModule({ label, code });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((message) => message.type === "error");
    if (errors.length > 0) {
      throw new Error(errors.map((message) => `${label}: ${message.lineNum}:${message.linePos} ${message.message}`).join("\n"));
    }
    for (const message of info.messages) {
      if (message.type === "warning") console.warn(`${label}: ${message.lineNum}:${message.linePos} ${message.message}`);
    }
    return module;
  };
  const pipeline = (module: GPUShaderModule, entryPoint: string, label = entryPoint, constants?: Record<string, number>) =>
    device.createComputePipeline({
      label,
      layout: "auto",
      compute: constants ? { module, entryPoint, constants } : { module, entryPoint },
    });
  const bindGroup = (pipe: GPUComputePipeline, entries: GPUBindGroupEntry[], index = 0) => device.createBindGroup({
    label: pipe.label,
    layout: pipe.getBindGroupLayout(index),
    entries,
  });
  const pairGroup = (build: (slot: Slot) => GPUBindGroup): [GPUBindGroup, GPUBindGroup] => [build(0), build(1)];
  const gridGroup = (build: (a: Slot, b: Slot) => GPUBindGroup): [[GPUBindGroup, GPUBindGroup], [GPUBindGroup, GPUBindGroup]] => [
    [build(0, 0), build(0, 1)],
    [build(1, 0), build(1, 1)],
  ];

  const run = (encoder: GPUCommandEncoder, pipe: GPUComputePipeline, group0: GPUBindGroup, size: number, group1?: GPUBindGroup) => {
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, group0);
    if (group1) pass.setBindGroup(1, group1);
    pass.dispatchWorkgroups(Math.ceil(size / 8), Math.ceil(size / 8), Math.ceil(size / 4));
    pass.end();
  };
  const runIndirect = (encoder: GPUCommandEncoder, pipe: GPUComputePipeline, group0: GPUBindGroup, group1: GPUBindGroup, indirect: GPUBuffer) => {
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, group0);
    pass.setBindGroup(1, group1);
    pass.dispatchWorkgroupsIndirect(indirect, 0);
    pass.end();
  };
  const runCount = (encoder: GPUCommandEncoder, pipe: GPUComputePipeline, group0: GPUBindGroup, count: number, width = 64) => {
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, group0);
    pass.dispatchWorkgroups(Math.ceil(count / width));
    pass.end();
  };

  const clearModule = await compile(clearShader, "clear");
  const clearVector = pipeline(clearModule, "clear_vector");
  const advectModule = await compile(advectShader, "advect");
  const advectScalar = pipeline(advectModule, "advect_scalar");
  const advectVelocity = pipeline(advectModule, "advect_velocity");
  const maccormack = pipeline(advectModule, "maccormack");
  const emitModule = await compile(emitShader, "emit");
  const emitScalar = pipeline(emitModule, "emit_scalar");
  const emitVelocity = pipeline(emitModule, "emit_velocity");
  const divergence = pipeline(await compile(divergenceShader, "divergence"), "divergence");
  const jacobiModule = await compile(jacobiShader, "jacobi");
  const jacobiFine = pipeline(jacobiModule, "jacobi", "jacobi fine", { RHS_ALPHA: 1 });
  const jacobiCoarse = pipeline(jacobiModule, "jacobi", "jacobi coarse", { RHS_ALPHA: 0 });
  const residualModule = await compile(residualShader, "residual");
  const residualFine = pipeline(residualModule, "residual", "residual fine", { RHS_ALPHA: 1 });
  const residualCoarse = pipeline(residualModule, "residual", "residual coarse", { RHS_ALPHA: 0 });
  const restrict = pipeline(await compile(restrictShader, "restrict"), "coarsen");
  const prolongate = pipeline(await compile(prolongateShader, "prolongate"), "prolongate");
  const subtract = pipeline(await compile(gradientShader, "gradient"), "subtract");
  const boundary = pipeline(await compile(boundaryShader, "boundary"), "boundary");
  const turbulenceModule = await compile(turbulenceShader, "turbulence");
  const vorticity = pipeline(turbulenceModule, "vorticity");
  const confine = pipeline(turbulenceModule, "confine");
  const present = pipeline(await compile(presentShader, "present"), "present");
  const temporal = pipeline(await compile(temporalShader, "temporal"), "temporal");
  const shadow = pipeline(await compile(shadowShader, "shadow"), "shadow");
  const brickModule = await compile(bricksShader, "bricks");
  const markScalar = pipeline(brickModule, "mark_scalar");
  const markVelocity = pipeline(brickModule, "mark_velocity");
  const dilateBricks = pipeline(brickModule, "dilate");
  const compactBricks = pipeline(brickModule, "compact");
  const writeIndirect = pipeline(brickModule, "write_indirect");
  const dilateOccupancy = pipeline(brickModule, "dilate_occupancy");

  const stored = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
  const pressureUsage = stored | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;

  const denseInfo = device.createBuffer({ label: "dense dispatch", size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const sparseInfo = device.createBuffer({ label: "sparse dispatch", size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(denseInfo, 0, new Uint32Array([0, 0, 0, 0]));
  device.queue.writeBuffer(sparseInfo, 0, new Uint32Array([1, 0, 0, 0]));
  const dummyBricks = device.createBuffer({ label: "dense bricks", size: 256, usage: GPUBufferUsage.STORAGE });
  const bindSparse = (pipe: GPUComputePipeline, bricks: GPUBuffer, info: GPUBuffer) => bindGroup(pipe, [
    { binding: 0, resource: { buffer: bricks } },
    { binding: 1, resource: { buffer: info } },
  ], 1);
  const jacobiCoarse1 = bindSparse(jacobiCoarse, dummyBricks, denseInfo);
  const residualFine1 = bindSparse(residualFine, dummyBricks, denseInfo);
  const residualCoarse1 = bindSparse(residualCoarse, dummyBricks, denseInfo);

  const linearSampler = device.createSampler({
    label: "linear",
    magFilter: "linear",
    minFilter: "linear",
    mipmapFilter: "nearest",
    addressModeU: "clamp-to-edge",
    addressModeV: "clamp-to-edge",
    addressModeW: "clamp-to-edge",
  });

  const makeFields = (velocitySize: number, scalarSize: number): Fields => {
    if (velocitySize % 32 !== 0 || scalarSize % 32 !== 0) {
      throw new Error("Grid sizes must be multiples of 32.");
    }
    const textures: GPUTexture[] = [];
    const buffers: GPUBuffer[] = [];
    const makeTex = (label: string, format: GPUTextureFormat, size: number, usage: number): Tex => {
      const texture = device.createTexture({ label, size: [size, size, size], dimension: "3d", format, usage });
      textures.push(texture);
      return { texture, view: texture.createView() };
    };
    const makeCleared = (label: string, format: GPUTextureFormat, size: number, usage: number): Cleared => {
      const tex = makeTex(label, format, size, usage);
      return { ...tex, clear: bindGroup(clearVector, [{ binding: 0, resource: tex.view }]) };
    };
    const makePair = (label: string, format: GPUTextureFormat, size: number, usage: number): Pair => ({
      readIndex: 0,
      items: [
        makeCleared(`${label} 0`, format, size, usage),
        makeCleared(`${label} 1`, format, size, usage),
      ],
    });
    const makeStorage = (label: string, size: number, usage: number) => {
      const buffer = device.createBuffer({ label, size, usage });
      buffers.push(buffer);
      return buffer;
    };

    const scalars = makePair("scalars", "rgba16float", scalarSize, stored);
    const velocity = makePair("velocity", "rgba16float", velocitySize, stored);
    const pressure = makePair("pressure", "rgba16float", velocitySize, pressureUsage);
    const scalarHat = makeCleared("scalar hat", "rgba16float", scalarSize, stored);
    const velocityHat = makeCleared("velocity hat", "rgba16float", velocitySize, stored);
    const shadowSize = Math.max(1, scalarSize >> 1);
    const shadowTex = makeTex("shadow", "rgba16float", shadowSize, stored);
    const coarse: CoarseLevel[] = [1, 2, 3].map((shift) => {
      const size = velocitySize >> shift;
      const levelPressure = makePair(`pressure ${size}`, "rgba16float", size, pressureUsage);
      const rhs = makeTex(`rhs ${size}`, "r32float", size, stored);
      return {
        size,
        pressure: levelPressure,
        rhs,
        jacobi: pairGroup((slot) => bindGroup(jacobiCoarse, [
          { binding: 0, resource: levelPressure.items[slot].view },
          { binding: 1, resource: rhs.view },
          { binding: 2, resource: levelPressure.items[flip(slot)].view },
        ])),
        residual: pairGroup((slot) => bindGroup(residualCoarse, [
          { binding: 0, resource: levelPressure.items[slot].view },
          { binding: 1, resource: rhs.view },
          { binding: 2, resource: levelPressure.items[flip(slot)].view },
        ])),
      };
    });

    const makeLink = (finer: Pair, coarser: CoarseLevel): Link => ({
      restrict: pairGroup((slot) => bindGroup(restrict, [
        { binding: 0, resource: finer.items[flip(slot)].view },
        { binding: 1, resource: coarser.rhs.view },
      ])),
      prolongate: gridGroup((fineRead, coarseRead) => bindGroup(prolongate, [
        { binding: 0, resource: finer.items[fineRead].view },
        { binding: 1, resource: coarser.pressure.items[coarseRead].view },
        { binding: 2, resource: finer.items[flip(fineRead)].view },
        { binding: 3, resource: linearSampler },
      ])),
    });
    const links = [
      makeLink(pressure, coarse[0]),
      makeLink(coarse[0].pressure, coarse[1]),
      makeLink(coarse[1].pressure, coarse[2]),
    ];

    const makeBricks = (label: string, gridSize: number) => {
      const dim = gridSize >> 3;
      const count = dim * dim * dim;
      return {
        dim,
        count,
        mask: makeStorage(`${label} mask`, count * 4, GPUBufferUsage.STORAGE),
        dilated: makeStorage(`${label} dilated`, count * 4, GPUBufferUsage.STORAGE),
        list: makeStorage(`${label} list`, count * 4, GPUBufferUsage.STORAGE),
        counter: makeStorage(`${label} counter`, 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
        indirect: makeStorage(`${label} indirect`, 256, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT),
        params: makeStorage(`${label} params`, 32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST),
      };
    };
    const scalarBrickBuf = makeBricks("scalar bricks", scalarSize);
    const velocityBrickBuf = makeBricks("velocity bricks", velocitySize);
    const occDim = scalarSize >> 5;
    const occCount = occDim * occDim * occDim;
    const occupancySource = makeStorage("occupancy", occCount * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const occupancyDilated = makeStorage("occupancy dilated", occCount * 4, GPUBufferUsage.STORAGE);
    const occupancyParams = makeStorage("occupancy params", 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(occupancyParams, 0, new Uint32Array([occDim, 0, 0, 0]));
    const markInfo = makeStorage("velocity mark info", 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(markInfo, 0, new Uint32Array([scalarSize >> 3, 0, 0, 0]));

    const scalarBricks: BrickSet = {
      ...scalarBrickBuf,
      mark: pairGroup((slot) => bindGroup(markScalar, [
        { binding: 0, resource: scalars.items[slot].view },
        { binding: 1, resource: { buffer: scalarBrickBuf.mask } },
        { binding: 2, resource: { buffer: occupancySource } },
      ])),
      dilate: bindGroup(dilateBricks, [
        { binding: 0, resource: { buffer: scalarBrickBuf.mask } },
        { binding: 1, resource: { buffer: scalarBrickBuf.dilated } },
        { binding: 2, resource: { buffer: scalarBrickBuf.params } },
      ]),
      compact: bindGroup(compactBricks, [
        { binding: 0, resource: { buffer: scalarBrickBuf.dilated } },
        { binding: 1, resource: { buffer: scalarBrickBuf.counter } },
        { binding: 2, resource: { buffer: scalarBrickBuf.list } },
        { binding: 3, resource: { buffer: scalarBrickBuf.params } },
      ]),
      indirectGroup: bindGroup(writeIndirect, [
        { binding: 0, resource: { buffer: scalarBrickBuf.counter } },
        { binding: 1, resource: { buffer: scalarBrickBuf.indirect } },
      ]),
    };
    const velocityBricks: BrickSet = {
      ...velocityBrickBuf,
      mark: pairGroup((slot) => bindGroup(markVelocity, [
        { binding: 0, resource: velocity.items[slot].view },
        { binding: 1, resource: { buffer: scalarBrickBuf.mask } },
        { binding: 2, resource: { buffer: velocityBrickBuf.mask } },
        { binding: 3, resource: { buffer: markInfo } },
      ])),
      dilate: bindGroup(dilateBricks, [
        { binding: 0, resource: { buffer: velocityBrickBuf.mask } },
        { binding: 1, resource: { buffer: velocityBrickBuf.dilated } },
        { binding: 2, resource: { buffer: velocityBrickBuf.params } },
      ]),
      compact: bindGroup(compactBricks, [
        { binding: 0, resource: { buffer: velocityBrickBuf.dilated } },
        { binding: 1, resource: { buffer: velocityBrickBuf.counter } },
        { binding: 2, resource: { buffer: velocityBrickBuf.list } },
        { binding: 3, resource: { buffer: velocityBrickBuf.params } },
      ]),
      indirectGroup: bindGroup(writeIndirect, [
        { binding: 0, resource: { buffer: velocityBrickBuf.counter } },
        { binding: 1, resource: { buffer: velocityBrickBuf.indirect } },
      ]),
    };

    const withSampler = (slot: Slot, velocitySlot: Slot): GPUBindGroupEntry[] => [
      { binding: 2, resource: linearSampler },
      { binding: 1, resource: velocity.items[velocitySlot].view },
      { binding: 0, resource: scalars.items[slot].view },
    ];
    const created: Fields = {
      velocitySize,
      scalarSize,
      shadowSize,
      occDim,
      textures,
      buffers,
      scalars,
      velocity,
      pressure,
      scalarHat,
      velocityHat,
      shadow: shadowTex,
      shadowGroup: pairGroup((slot) => bindGroup(shadow, [
        { binding: 0, resource: scalars.items[slot].view },
        { binding: 1, resource: linearSampler },
        { binding: 2, resource: shadowTex.view },
      ])),
      coarse,
      links,
      scalarBricks,
      velocityBricks,
      occupancy: {
        source: occupancySource,
        dilated: occupancyDilated,
        dilate: bindGroup(dilateOccupancy, [
          { binding: 0, resource: { buffer: occupancySource } },
          { binding: 1, resource: { buffer: occupancyDilated } },
          { binding: 2, resource: { buffer: occupancyParams } },
        ]),
      },
      advectScalar: gridGroup((slot, velocitySlot) => bindGroup(advectScalar, [
        ...withSampler(slot, velocitySlot),
        { binding: 3, resource: scalarHat.view },
      ])),
      advectVelocity: pairGroup((slot) => bindGroup(advectVelocity, [
        { binding: 4, resource: velocity.items[slot].view },
        { binding: 5, resource: velocity.items[flip(slot)].view },
        { binding: 11, resource: linearSampler },
      ])),
      maccormack: gridGroup((slot, velocitySlot) => bindGroup(maccormack, [
        { binding: 6, resource: scalars.items[slot].view },
        { binding: 7, resource: velocity.items[velocitySlot].view },
        { binding: 8, resource: linearSampler },
        { binding: 9, resource: scalarHat.view },
        { binding: 10, resource: scalars.items[flip(slot)].view },
      ])),
      vorticity: pairGroup((slot) => bindGroup(vorticity, [
        { binding: 0, resource: velocity.items[slot].view },
        { binding: 1, resource: velocityHat.view },
      ])),
      confine: gridGroup((slot, velocitySlot) => bindGroup(confine, [
        { binding: 0, resource: velocity.items[velocitySlot].view },
        { binding: 1, resource: velocityHat.view },
        { binding: 2, resource: scalars.items[flip(slot)].view },
        { binding: 3, resource: velocity.items[flip(velocitySlot)].view },
        { binding: 4, resource: { buffer: turbulenceBuffer } },
        { binding: 5, resource: linearSampler },
      ])),
      emitScalar: pairGroup((slot) => bindGroup(emitScalar, [
        { binding: 0, resource: scalars.items[slot].view },
        { binding: 1, resource: { buffer: emitterBuffer } },
        { binding: 2, resource: scalars.items[flip(slot)].view },
      ])),
      emitVelocity: pairGroup((slot) => bindGroup(emitVelocity, [
        { binding: 3, resource: velocity.items[slot].view },
        { binding: 4, resource: { buffer: emitterBuffer } },
        { binding: 5, resource: velocity.items[flip(slot)].view },
      ])),
      boundary: pairGroup((slot) => bindGroup(boundary, [
        { binding: 0, resource: velocity.items[slot].view },
        { binding: 1, resource: velocity.items[flip(slot)].view },
      ])),
      divergence: pairGroup((slot) => bindGroup(divergence, [
        { binding: 0, resource: velocity.items[slot].view },
        { binding: 1, resource: velocity.items[flip(slot)].view },
      ])),
      subtract: gridGroup((velocitySlot, pressureSlot) => bindGroup(subtract, [
        { binding: 0, resource: velocity.items[velocitySlot].view },
        { binding: 1, resource: pressure.items[pressureSlot].view },
        { binding: 2, resource: velocity.items[flip(velocitySlot)].view },
      ])),
      jacobiFine: gridGroup((pressureSlot, velocitySlot) => bindGroup(jacobiFine, [
        { binding: 0, resource: pressure.items[pressureSlot].view },
        { binding: 1, resource: velocity.items[velocitySlot].view },
        { binding: 2, resource: pressure.items[flip(pressureSlot)].view },
      ])),
      residualFine: gridGroup((pressureSlot, velocitySlot) => bindGroup(residualFine, [
        { binding: 0, resource: pressure.items[pressureSlot].view },
        { binding: 1, resource: velocity.items[velocitySlot].view },
        { binding: 2, resource: pressure.items[flip(pressureSlot)].view },
      ])),
      group1: {
        advectScalar: bindSparse(advectScalar, scalarBricks.list, sparseInfo),
        advectVelocity: bindSparse(advectVelocity, velocityBricks.list, sparseInfo),
        maccormack: bindSparse(maccormack, scalarBricks.list, sparseInfo),
        vorticity: bindSparse(vorticity, velocityBricks.list, sparseInfo),
        confine: bindSparse(confine, velocityBricks.list, sparseInfo),
        emitScalar: bindSparse(emitScalar, scalarBricks.list, sparseInfo),
        emitVelocity: bindSparse(emitVelocity, velocityBricks.list, sparseInfo),
        boundary: bindSparse(boundary, velocityBricks.list, sparseInfo),
        divergence: bindSparse(divergence, velocityBricks.list, sparseInfo),
        subtract: bindSparse(subtract, velocityBricks.list, sparseInfo),
        jacobi: bindSparse(jacobiFine, velocityBricks.list, sparseInfo),
      },
    };

    const encoder = device.createCommandEncoder();
    const clearBoth = (pair: Pair, size: number) => {
      run(encoder, clearVector, pair.items[0].clear, size);
      run(encoder, clearVector, pair.items[1].clear, size);
    };
    clearBoth(created.scalars, scalarSize);
    clearBoth(created.velocity, velocitySize);
    clearBoth(created.pressure, velocitySize);
    run(encoder, clearVector, created.scalarHat.clear, scalarSize);
    run(encoder, clearVector, created.velocityHat.clear, velocitySize);
    for (const level of created.coarse) {
      run(encoder, clearVector, level.pressure.items[0].clear, level.size);
      run(encoder, clearVector, level.pressure.items[1].clear, level.size);
    }
    device.queue.submit([encoder.finish()]);
    return created;
  };

  const turbulenceBuffer = device.createBuffer({
    size: 32,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  // confinement, noise, time, dt, buoyancy, then three pads so the uniform stays 32 bytes.
  const turbulenceValue = new Float32Array(8);
  let simTime = 0;
  const showTune = (input: HTMLInputElement, label: Element) => {
    label.textContent = Number(input.value).toFixed(2);
  };
  showTune(confineInput, confineLabel);
  showTune(curlInput, curlLabel);
  showTune(buoyancyInput, buoyancyLabel);
  confineInput.addEventListener("input", () => showTune(confineInput, confineLabel));
  curlInput.addEventListener("input", () => showTune(curlInput, curlLabel));
  buoyancyInput.addEventListener("input", () => showTune(buoyancyInput, buoyancyLabel));

  const emitterBuffer = device.createBuffer({
    size: 64,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  // center.xyz, radius, vel_size.xyz, painting, inject.xyz, dose, color.xyz.
  // center and radius are velocity voxels. inject is cursor velocity in voxels per time unit.
  const emitterValue = new Float32Array(16);
  let injectHue = Math.random();
  const writeInjectColor = (dt: number) => {
    injectHue = (injectHue + dt * HUE_TURNS_PER_SEC) % 1;
    const [r, g, b] = hsvToRgb(injectHue, INJECT_SATURATION, 1);
    emitterValue[12] = r;
    emitterValue[13] = g;
    emitterValue[14] = b;
  };
  writeInjectColor(0);
  let radiusFraction = 1 / 8;
  const writeEmitter = () => {
    device.queue.writeBuffer(emitterBuffer, 0, emitterValue);
  };
  const configureGrid = (placeCenter = false) => {
    const grid = fields.velocitySize;
    const radiusMax = Math.max(1, grid >> 1);
    const radius = Math.min(radiusMax, Math.max(1, Math.round(radiusFraction * grid)));
    radiusInput.max = String(radiusMax);
    radiusInput.value = String(radius);
    radiusLabel.textContent = radiusInput.value;
    if (placeCenter) {
      emitterValue[0] = grid / 2;
      emitterValue[1] = grid / 2;
      emitterValue[2] = grid / 2;
    }
    emitterValue[3] = radius;
    emitterValue[4] = grid;
    emitterValue[5] = grid;
    emitterValue[6] = grid;
    writeEmitter();
    resolutionLabel.textContent = `sim ${fields.velocitySize} · visual ${fields.scalarSize}`;
    for (const button of resolutionRoot.querySelectorAll("button")) {
      const size = Number(button.dataset.size);
      const selected = button.dataset.kind === "sim" ? size === fields.velocitySize : size === fields.scalarSize;
      button.classList.toggle("active", selected);
    }
  };

  const destroyFields = (set: Fields) => {
    for (const texture of set.textures) texture.destroy();
    for (const buffer of set.buffers) buffer.destroy();
  };

  let fields = makeFields(128, 256);
  configureGrid(true);
  let retired = Promise.resolve();
  const retire = (destroy: () => void) => {
    retired = retired.then(async () => {
      await device.queue.onSubmittedWorkDone();
      destroy();
    });
  };
  const selectGrid = (velocitySize: number, scalarSize: number) => {
    if (velocitySize === fields.velocitySize && scalarSize === fields.scalarSize) return;
    resolutionError.textContent = "";
    const limit = device.limits.maxTextureDimension3D;
    if (velocitySize > limit || scalarSize > limit) {
      resolutionError.textContent = `This GPU allows 3D textures up to ${limit}.`;
      return;
    }
    let created: Fields;
    try {
      created = makeFields(velocitySize, scalarSize);
    } catch (error) {
      console.error(error);
      resolutionError.textContent = `Could not allocate sim ${velocitySize} · visual ${scalarSize}.`;
      return;
    }
    const previous = fields;
    const scale = velocitySize / previous.velocitySize;
    emitterValue[0] *= scale;
    emitterValue[1] *= scale;
    emitterValue[2] *= scale;
    fields = created;
    historyReady = false;
    configureGrid();
    retire(() => destroyFields(previous));
  };
  resolutionRoot.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    const button = target.closest("button");
    if (!button) return;
    const size = Number(button.dataset.size);
    if (!Number.isFinite(size)) return;
    if (button.dataset.kind === "sim") selectGrid(size, fields.scalarSize);
    if (button.dataset.kind === "visual") selectGrid(fields.velocitySize, size);
  });
  radiusInput.addEventListener("input", () => {
    const radius = Number(radiusInput.value);
    radiusFraction = radius / fields.velocitySize;
    radiusLabel.textContent = radiusInput.value;
    emitterValue[3] = radius;
    writeEmitter();
  });
  // Orbit around the look target. Pitch stays off ±90° so the basis stays defined.
  let yaw = 0.8;
  let pitch = 0.35;
  let distance = 2.4;
  let targetX = 0;
  let targetY = 0;
  let targetZ = 0;
  const pitchLimit = Math.PI / 2 - 0.02;
  const viewBasis = () => {
    const cosPitch = Math.cos(pitch);
    const sinPitch = Math.sin(pitch);
    const cosYaw = Math.cos(yaw);
    const sinYaw = Math.sin(yaw);
    const ox = distance * cosPitch * sinYaw;
    const oy = distance * sinPitch;
    const oz = distance * cosPitch * cosYaw;
    const forwardLength = Math.hypot(ox, oy, oz);
    const fx = -ox / forwardLength;
    const fy = -oy / forwardLength;
    const fz = -oz / forwardLength;
    let rx = -fz;
    let ry = 0;
    let rz = fx;
    const rightLength = Math.hypot(rx, ry, rz);
    rx /= rightLength;
    ry /= rightLength;
    rz /= rightLength;
    return {
      ox, oy, oz,
      fx, fy, fz,
      rx, ry, rz,
      ux: ry * fz - rz * fy,
      uy: rz * fx - rx * fz,
      uz: rx * fy - ry * fx,
    };
  };
  canvas.style.touchAction = "none";
  // Screen position of the brush. Middle-drag orbits. Shift+middle-drag pans. Left-hold paints.
  let cursorU = 0.5;
  let cursorV = 0.5;
  let prevU = 0.5;
  let prevV = 0.5;
  let pointerSeen = false;
  let placeBrush = false;
  let painting = false;
  let orbiting = false;
  const pointerUv = (event: PointerEvent) => {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    return {
      u: (event.clientX - rect.left) / rect.width,
      v: (event.clientY - rect.top) / rect.height,
    };
  };
  const placeAt = (event: PointerEvent) => {
    const uv = pointerUv(event);
    if (!uv) return;
    cursorU = prevU = uv.u;
    cursorV = prevV = uv.v;
    pointerSeen = true;
    placeBrush = true;
  };
  canvas.addEventListener("pointerdown", (event) => {
    if (event.button === 1) {
      event.preventDefault();
      orbiting = true;
      canvas.setPointerCapture(event.pointerId);
      return;
    }
    if (event.button !== 0) return;
    placeAt(event);
    painting = true;
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if ((event.buttons & 4) !== 0) {
      if (event.shiftKey) {
        const basis = viewBasis();
        const pan = distance * 2 / Math.max(canvas.clientHeight, 1);
        
        targetX -= (basis.rx * event.movementX - basis.ux * event.movementY) * pan;
        targetY -= (basis.ry * event.movementX - basis.uy * event.movementY) * pan;
        targetZ -= (basis.rz * event.movementX - basis.uz * event.movementY) * pan;
      } else {
        yaw -= event.movementX * 0.005;
        pitch = Math.min(pitchLimit, Math.max(-pitchLimit, pitch + event.movementY * 0.005));
      }
      return;
    }
    const uv = pointerUv(event);
    if (!uv) return;
    // The first sample only places the brush. Motion after that is a real stroke.
    if (!pointerSeen) {
      prevU = uv.u;
      prevV = uv.v;
      pointerSeen = true;
      placeBrush = true;
    }
    cursorU = uv.u;
    cursorV = uv.v;
  });
  // Drop the gesture. Otherwise the next hover treats the whole drag as a fling.
  const releasePointer = (event: PointerEvent) => {
    if (event.button === 1) {
      orbiting = false;
      return;
    }
    if (event.button !== 0) return;
    painting = false;
    placeBrush = false;
    const uv = pointerUv(event);
    if (!uv) return;
    cursorU = prevU = uv.u;
    cursorV = prevV = uv.v;
    pointerSeen = true;
  };
  canvas.addEventListener("pointerup", releasePointer);
  canvas.addEventListener("pointercancel", releasePointer);
  canvas.addEventListener("auxclick", (event) => {
    if (event.button === 1) event.preventDefault();
  });
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    distance = Math.min(8, Math.max(0.25, distance * Math.exp(event.deltaY * 0.001)));
  }, { passive: false });

  // Four vec3 uniforms for the current camera, then the same four from last frame.
  const cameraBuffer = device.createBuffer({
    size: 128,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const cameraValue = new Float32Array(32);
  const currCam = new Float32Array(16);
  const prevCam = new Float32Array(16);
  let hasPrevCam = false;
  const writeCamera = () => {
    const basis = viewBasis();
    currCam[0] = targetX + basis.ox;
    currCam[1] = targetY + basis.oy;
    currCam[2] = targetZ + basis.oz;
    currCam[4] = basis.rx;
    currCam[5] = basis.ry;
    currCam[6] = basis.rz;
    currCam[8] = basis.ux;
    currCam[9] = basis.uy;
    currCam[10] = basis.uz;
    currCam[12] = basis.fx;
    currCam[13] = basis.fy;
    currCam[14] = basis.fz;
    if (!hasPrevCam) {
      prevCam.set(currCam);
      hasPrevCam = true;
    }
    cameraValue.set(currCam, 0);
    cameraValue.set(prevCam, 16);
    device.queue.writeBuffer(cameraBuffer, 0, cameraValue);
    prevCam.set(currCam);
  };

  // Hit on the view plane through the origin. Matches present.wgsl: ray = forward + right * ndc.x + up * ndc.y.
  const cursorOnPlane = (u: number, v: number) => {
    const aspect = canvas.width / Math.max(canvas.height, 1);
    const ndcX = (u * 2 - 1) * aspect;
    const ndcY = 1 - 2 * v;
    const rx = currCam[4];
    const ry = currCam[5];
    const rz = currCam[6];
    const ux = currCam[8];
    const uy = currCam[9];
    const uz = currCam[10];
    const fx = currCam[12];
    const fy = currCam[13];
    const fz = currCam[14];
    const cx = currCam[0];
    const cy = currCam[1];
    const cz = currCam[2];
    const scale = -(cx * fx + cy * fy + cz * fz);
    if (scale <= 0.05) return null;
    return {
      x: cx + scale * (fx + rx * ndcX + ux * ndcY),
      y: cy + scale * (fy + ry * ndcX + uy * ndcY),
      z: cz + scale * (fz + rz * ndcX + uz * ndcY),
    };
  };
  const clipToCube = (point: { x: number; y: number; z: number }) => {
    let scale = 1;
    const ax = Math.abs(point.x);
    const ay = Math.abs(point.y);
    const az = Math.abs(point.z);
    if (ax > 0.5) scale = Math.min(scale, 0.5 / ax);
    if (ay > 0.5) scale = Math.min(scale, 0.5 / ay);
    if (az > 0.5) scale = Math.min(scale, 0.5 / az);
    return { x: point.x * scale, y: point.y * scale, z: point.z * scale };
  };
  const writeCursorEmitter = () => {
    const grid = fields.velocitySize;
    if (orbiting || !painting) {
      emitterValue[8] = 0;
      emitterValue[9] = 0;
      emitterValue[10] = 0;
      writeEmitter();
      return;
    }
    const moved = cursorU !== prevU || cursorV !== prevV;
    if (!placeBrush && !moved) {
      emitterValue[8] = 0;
      emitterValue[9] = 0;
      emitterValue[10] = 0;
      writeEmitter();
      return;
    }
    const currPoint = cursorOnPlane(cursorU, cursorV);
    if (!currPoint) {
      emitterValue[8] = 0;
      emitterValue[9] = 0;
      emitterValue[10] = 0;
      writeEmitter();
      return;
    }
    const curr = clipToCube(currPoint);
    if (moved) {
      const prevPoint = cursorOnPlane(prevU, prevV);
      const prev = clipToCube(prevPoint ?? currPoint);
      // One sim step covers the brush travel, scaled so projection doesn't swallow the stroke.
      const voxelsPerTime = (grid / DT) * INJECT_GAIN;
      emitterValue[8] = (curr.x - prev.x) * voxelsPerTime;
      emitterValue[9] = (curr.y - prev.y) * voxelsPerTime;
      emitterValue[10] = (curr.z - prev.z) * voxelsPerTime;
    } else {
      emitterValue[8] = 0;
      emitterValue[9] = 0;
      emitterValue[10] = 0;
    }
    placeBrush = false;
    const voxel = (world: number) => Math.min(grid, Math.max(0, (world + 0.5) * grid));
    emitterValue[0] = voxel(curr.x);
    emitterValue[1] = voxel(curr.y);
    emitterValue[2] = voxel(curr.z);
    prevU = cursorU;
    prevV = cursorV;
    writeEmitter();
  };

  const frameBytes = new ArrayBuffer(16);
  const frameFloat = new Float32Array(frameBytes);
  const frameUint = new Uint32Array(frameBytes);
  const frameBuffer = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  let frameIndex = 0;
  const writeFrame = (mix: number, occDim: number) => {
    frameFloat[0] = frameIndex;
    frameFloat[1] = mix;
    frameUint[2] = occDim;
    frameUint[3] = 0;
    device.queue.writeBuffer(frameBuffer, 0, frameBytes);
  };

  const brickParamBytes = new ArrayBuffer(32);
  const brickParamFloat = new Float32Array(brickParamBytes);
  const brickParamUint = new Uint32Array(brickParamBytes);
  const writeBrickParams = (buffer: GPUBuffer, center: [number, number, number], radius: number, paintingFlag: number, shell: number, dim: number) => {
    // vec3 occupies 12 bytes. The following f32 starts at byte 12, not 16.
    brickParamFloat[0] = center[0];
    brickParamFloat[1] = center[1];
    brickParamFloat[2] = center[2];
    brickParamFloat[3] = radius;
    brickParamFloat[4] = paintingFlag;
    brickParamUint[5] = shell;
    brickParamUint[6] = dim;
    device.queue.writeBuffer(buffer, 0, brickParamBytes);
  };

  type ScreenTargets = {
    width: number;
    height: number;
    halfW: number;
    halfH: number;
    half: GPUTexture;
    halfView: GPUTextureView;
    history: [GPUTexture, GPUTexture];
    historyView: [GPUTextureView, GPUTextureView];
    read: Slot;
  };
  let screen: ScreenTargets | null = null;
  let historyReady = false;
  const ensureScreen = (width: number, height: number) => {
    const halfW = Math.max(1, Math.floor(width / 2));
    const halfH = Math.max(1, Math.floor(height / 2));
    if (screen && screen.width === width && screen.height === height) return;
    const previous = screen;
    const allocate = (label: string, w: number, h: number) => {
      const texture = device.createTexture({
        label,
        size: [w, h],
        format: "rgba16float",
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      });
      return { texture, view: texture.createView() };
    };
    const half = allocate("half color", halfW, halfH);
    const history0 = allocate("history 0", width, height);
    const history1 = allocate("history 1", width, height);
    screen = {
      width,
      height,
      halfW,
      halfH,
      half: half.texture,
      halfView: half.view,
      history: [history0.texture, history1.texture],
      historyView: [history0.view, history1.view],
      read: 0,
    };
    historyReady = false;
    if (previous) {
      retire(() => {
        previous.half.destroy();
        previous.history[0].destroy();
        previous.history[1].destroy();
      });
    }
  };

  let presentCache: { fields: Fields; half: GPUTexture; groups: [GPUBindGroup, GPUBindGroup] } | null = null;
  const presentGroup = (scalarIndex: Slot, target: ScreenTargets) => {
    if (!presentCache || presentCache.fields !== fields || presentCache.half !== target.half) {
      presentCache = {
        fields,
        half: target.half,
        groups: pairGroup((slot) => bindGroup(present, [
          { binding: 0, resource: target.halfView },
          { binding: 1, resource: fields.scalars.items[slot].view },
          { binding: 2, resource: linearSampler },
          { binding: 3, resource: { buffer: cameraBuffer } },
          { binding: 4, resource: { buffer: frameBuffer } },
          { binding: 5, resource: fields.shadow.view },
          { binding: 6, resource: { buffer: fields.occupancy.dilated } },
        ])),
      };
    }
    return presentCache.groups[scalarIndex];
  };

  const clearDest = (encoder: GPUCommandEncoder, pair: Pair, size: number) => {
    run(encoder, clearVector, pair.items[flip(pair.readIndex)].clear, size);
  };
  const copyPressure = (encoder: GPUCommandEncoder, pair: Pair, size: number) => {
    encoder.copyTextureToTexture(
      { texture: pair.items[pair.readIndex].texture },
      { texture: pair.items[flip(pair.readIndex)].texture },
      { width: size, height: size, depthOrArrayLayers: size },
    );
  };

  let last = performance.now();
  let sampleMs = 0;
  let sampleFrames = 0;

  const frame = () => {
    const { scalars, velocity, pressure, scalarHat, velocityHat, coarse, links, velocitySize, scalarSize, scalarBricks, velocityBricks, occupancy, group1 } = fields;
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(canvas.clientWidth * scale));
    const height = Math.max(1, Math.floor(canvas.clientHeight * scale));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    ensureScreen(width, height);
    const target = screen;
    if (!target) throw new Error("Missing half-resolution target.");

    const wallDt = Math.min(0.05, (performance.now() - last) / 1000);
    writeInjectColor(paused ? 0 : wallDt);
    writeCamera();
    writeCursorEmitter();
    const cursorSpeed = Math.hypot(emitterValue[8], emitterValue[9], emitterValue[10]);
    const injecting = painting && !orbiting && cursorSpeed > 0;
    emitterValue[3] = Number(radiusInput.value);
    emitterValue[7] = injecting ? 1 : 0;
    emitterValue[11] = Math.min(DOSE_CAP, cursorSpeed * DOSE_PER_SPEED);
    writeEmitter();
    const scalarScale = scalarSize / velocitySize;
    const brush: [number, number, number] = [emitterValue[0], emitterValue[1], emitterValue[2]];
    writeBrickParams(scalarBricks.params, [brush[0] * scalarScale, brush[1] * scalarScale, brush[2] * scalarScale], emitterValue[3] * scalarScale, injecting ? 1 : 0, 0, scalarBricks.dim);
    writeBrickParams(velocityBricks.params, brush, emitterValue[3], injecting ? 1 : 0, 1, velocityBricks.dim);
    writeFrame(historyReady ? HISTORY_MIX : 0, fields.occDim);

    const encoder = device.createCommandEncoder();
    if (!paused) {
      const confinement = Number(confineInput.value);
      const curl = Number(curlInput.value);
      const buoyancy = Number(buoyancyInput.value);
      turbulenceValue[0] = confinement;
      turbulenceValue[1] = curl;
      turbulenceValue[2] = simTime;
      turbulenceValue[3] = DT;
      turbulenceValue[4] = buoyancy;
      simTime += DT;
      device.queue.writeBuffer(turbulenceBuffer, 0, turbulenceValue);

      encoder.clearBuffer(scalarBricks.counter);
      encoder.clearBuffer(velocityBricks.counter);
      encoder.clearBuffer(occupancy.source);
      runCount(encoder, markScalar, scalarBricks.mark[scalars.readIndex], scalarBricks.count);
      runCount(encoder, markVelocity, velocityBricks.mark[velocity.readIndex], velocityBricks.count);
      runCount(encoder, dilateBricks, scalarBricks.dilate, scalarBricks.count);
      runCount(encoder, dilateBricks, velocityBricks.dilate, velocityBricks.count);
      runCount(encoder, dilateOccupancy, occupancy.dilate, fields.occDim ** 3);
      runCount(encoder, compactBricks, scalarBricks.compact, scalarBricks.count);
      runCount(encoder, compactBricks, velocityBricks.compact, velocityBricks.count);
      runCount(encoder, writeIndirect, scalarBricks.indirectGroup, 1, 1);
      runCount(encoder, writeIndirect, velocityBricks.indirectGroup, 1, 1);

      run(encoder, clearVector, scalarHat.clear, scalarSize);
      runIndirect(encoder, advectScalar, fields.advectScalar[scalars.readIndex][velocity.readIndex], group1.advectScalar, scalarBricks.indirect);
      clearDest(encoder, velocity, velocitySize);
      runIndirect(encoder, advectVelocity, fields.advectVelocity[velocity.readIndex], group1.advectVelocity, velocityBricks.indirect);

      clearDest(encoder, scalars, scalarSize);
      runIndirect(encoder, maccormack, fields.maccormack[scalars.readIndex][velocity.readIndex], group1.maccormack, scalarBricks.indirect);

      // Sharpen the ring and wrinkle it at the voxel scale before the emitter
      // adds into the source and the projection removes the extra divergence.
      if (confinement > 0 || curl > 0 || buoyancy !== 0) {
        swap(velocity);
        if (confinement > 0) {
          run(encoder, clearVector, velocityHat.clear, velocitySize);
          runIndirect(encoder, vorticity, fields.vorticity[velocity.readIndex], group1.vorticity, velocityBricks.indirect);
        }
        clearDest(encoder, velocity, velocitySize);
        runIndirect(encoder, confine, fields.confine[scalars.readIndex][velocity.readIndex], group1.confine, velocityBricks.indirect);
      }

      // Read the post-advection field and write the other buffer, so a moving
      // brush can add without the swap putting a stale copy back in front.
      if (injecting) {
        run(encoder, clearVector, scalars.items[scalars.readIndex].clear, scalarSize);
        runIndirect(encoder, emitScalar, fields.emitScalar[scalars.readIndex], group1.emitScalar, scalarBricks.indirect);
        run(encoder, clearVector, velocity.items[velocity.readIndex].clear, velocitySize);
        runIndirect(encoder, emitVelocity, fields.emitVelocity[velocity.readIndex], group1.emitVelocity, velocityBricks.indirect);
      } else {
        swap(scalars);
        swap(velocity);
      }

      // Outflow after advection, forces, and the emitter, before divergence.
      clearDest(encoder, velocity, velocitySize);
      runIndirect(encoder, boundary, fields.boundary[velocity.readIndex], group1.boundary, velocityBricks.indirect);
      swap(velocity);

      clearDest(encoder, velocity, velocitySize);
      runIndirect(encoder, divergence, fields.divergence[velocity.readIndex], group1.divergence, velocityBricks.indirect);
      swap(velocity);

      // One V-cycle. Fine Jacobi runs on active bricks. Residual, restriction,
      // prolongation, and the coarse grids stay dense so large-scale pressure still
      // sees the whole plume. The fine pressure keeps last frame's solution;
      // coarser levels solve a correction from zero.
      const smoothFine = (steps: number) => {
        for (let iteration = 0; iteration < steps; iteration++) {
          copyPressure(encoder, pressure, velocitySize);
          runIndirect(encoder, jacobiFine, fields.jacobiFine[pressure.readIndex][velocity.readIndex], group1.jacobi, velocityBricks.indirect);
          swap(pressure);
        }
      };
      const smoothLevel = (level: CoarseLevel, steps: number) => {
        for (let iteration = 0; iteration < steps; iteration++) {
          run(encoder, jacobiCoarse, level.jacobi[level.pressure.readIndex], level.size, jacobiCoarse1);
          swap(level.pressure);
        }
      };
      for (let index = 0; index < links.length; index++) {
        if (index === 0) {
          smoothFine(SMOOTH_STEPS);
          run(encoder, residualFine, fields.residualFine[pressure.readIndex][velocity.readIndex], velocitySize, residualFine1);
          run(encoder, restrict, links[0].restrict[pressure.readIndex], coarse[0].size);
        } else {
          const level = coarse[index - 1];
          smoothLevel(level, SMOOTH_STEPS);
          run(encoder, residualCoarse, level.residual[level.pressure.readIndex], level.size, residualCoarse1);
          run(encoder, restrict, links[index].restrict[level.pressure.readIndex], coarse[index].size);
        }
        const next = coarse[index];
        run(encoder, clearVector, next.pressure.items[next.pressure.readIndex].clear, next.size);
      }
      smoothLevel(coarse[coarse.length - 1], COARSE_STEPS);
      for (let index = links.length - 1; index >= 0; index--) {
        const finer = index === 0 ? pressure : coarse[index - 1].pressure;
        const coarser = coarse[index].pressure;
        const finerSize = index === 0 ? velocitySize : coarse[index - 1].size;
        run(encoder, prolongate, links[index].prolongate[finer.readIndex][coarser.readIndex], finerSize);
        swap(finer);
        if (index === 0) smoothFine(SMOOTH_STEPS);
        else smoothLevel(coarse[index - 1], SMOOTH_STEPS);
      }

      clearDest(encoder, velocity, velocitySize);
      runIndirect(encoder, subtract, fields.subtract[velocity.readIndex][pressure.readIndex], group1.subtract, velocityBricks.indirect);
      swap(velocity);

      clearDest(encoder, velocity, velocitySize);
      runIndirect(encoder, boundary, fields.boundary[velocity.readIndex], group1.boundary, velocityBricks.indirect);
      swap(velocity);

      run(encoder, shadow, fields.shadowGroup[scalars.readIndex], fields.shadowSize);
    }

    const draw = encoder.beginComputePass();
    draw.setPipeline(present);
    draw.setBindGroup(0, presentGroup(scalars.readIndex, target));
    draw.dispatchWorkgroups(Math.ceil(target.halfW / 8), Math.ceil(target.halfH / 8));
    draw.end();

    const historyWrite = flip(target.read);
    const upsample = encoder.beginComputePass();
    upsample.setPipeline(temporal);
    upsample.setBindGroup(0, bindGroup(temporal, [
      { binding: 0, resource: context.getCurrentTexture().createView() },
      { binding: 1, resource: target.halfView },
      { binding: 2, resource: target.historyView[target.read] },
      { binding: 3, resource: target.historyView[historyWrite] },
      { binding: 4, resource: linearSampler },
      { binding: 5, resource: { buffer: cameraBuffer } },
      { binding: 6, resource: { buffer: frameBuffer } },
      { binding: 7, resource: fields.scalars.items[scalars.readIndex].view },
    ]));
    upsample.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
    upsample.end();

    device.queue.submit([encoder.finish()]);
    target.read = historyWrite;
    historyReady = true;
    if (!paused) frameIndex += 1;

    const now = performance.now();
    sampleMs += now - last;
    sampleFrames += 1;
    last = now;
    if (sampleMs >= 200) {
      const ms = sampleMs / sampleFrames;
      stats.textContent = `${(1000 / ms).toFixed(0)} fps\n${ms.toFixed(2)} ms`;
      sampleMs = 0;
      sampleFrames = 0;
    }

    requestAnimationFrame(frame);
  };

  requestAnimationFrame(frame);
} catch (error) {
  document.body.textContent = error instanceof Error ? error.message : String(error);
}
