import advectShader from "./advect.wgsl?raw";
import boundaryShader from "./boundary.wgsl?raw";
import clearShader from "./clear.wgsl?raw";
import divergenceShader from "./divergence.wgsl?raw";
import emitShader from "./emit.wgsl?raw";
import gradientShader from "./gradient.wgsl?raw";
import jacobiShader from "./jacobi.wgsl?raw";
import presentShader from "./present.wgsl?raw";
import prolongateShader from "./prolongate.wgsl?raw";
import residualShader from "./residual.wgsl?raw";
import restrictShader from "./restrict.wgsl?raw";
import turbulenceShader from "./turbulence.wgsl?raw";
import { createSparseDomain } from "./sparse";

const SMOOTH_STEPS = 4;
const COARSE_STEPS = 20;
// Matches DT in advect.wgsl. Forces and the noise clock advance by one fluid step per frame.
const DT = 0.5;
// Cursor velocity is this many times its speed on the view plane. Above 1 throws past the brush.
const INJECT_GAIN = 2;
// Peak density added per voxel/time of cursor speed. A still cursor adds nothing.
const DOSE_PER_SPEED = 0.05;
const DOSE_CAP = 1.25;
// One full trip around the hue wheel every half second.
const HUE_TURNS_PER_SEC = 0.8;
const INJECT_SATURATION = 0.92;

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
const showMode = () => {
  modeLabel.textContent = `${mode} ${MODE_NAMES[mode - 1]}`;
};
showMode();
window.addEventListener("keydown", (event) => {
  if (event.key !== "1" && event.key !== "2" && event.key !== "3") return;
  mode = Number(event.key);
  showMode();
});

type GridPair = { read: GPUTexture; write: GPUTexture };
type Level = { size: number; pressure: GridPair; rhs: GPUTexture };

try {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error("WebGPU is not available.");
  if (!adapter.features.has("float32-filterable")) {
    throw new Error("float32-filterable is not available.");
  }
  // Aprons are a 10³ workgroup and read the same rgba16float pool they write.
  if (adapter.limits.maxComputeInvocationsPerWorkgroup < 1000) {
    throw new Error(`This GPU allows ${adapter.limits.maxComputeInvocationsPerWorkgroup} invocations per workgroup. The apron pass needs 1000.`);
  }
  if (!adapter.features.has("texture-formats-tier2")) {
    throw new Error("texture-formats-tier2 is not available.");
  }
  const device = await adapter.requestDevice({
    // The DOM feature union stops at tier1. The adapter check above is the real gate.
    requiredFeatures: ["float32-filterable", "texture-formats-tier2"] as GPUFeatureName[],
    requiredLimits: {
      maxComputeInvocationsPerWorkgroup: 1000,
    },
  });
  if (!device) throw new Error("WebGPU is not available.");
  device.addEventListener("uncapturederror", (event) => console.error(event.error));

  const context = canvas.getContext("webgpu");
  if (!context) throw new Error("Could not create a WebGPU context.");
  context.configure({
    device,
    format: "rgba8unorm",
    alphaMode: "opaque",
    usage: GPUTextureUsage.STORAGE_BINDING,
  });

  type Fields = {
    velocitySize: number;
    scalarSize: number;
    scalars: GridPair;
    velocity: GridPair;
    pressure: GridPair;
    divergenceGrid: GPUTexture;
    scalarHat: GPUTexture;
    velocityHat: GPUTexture;
    coarse: Level[];
  };

  const swap = (pair: GridPair) => {
    const previous = pair.read;
    pair.read = pair.write;
    pair.write = previous;
  };

  const shader = async (code: string, entryPoint: string) => {
    const module = device.createShaderModule({ label: entryPoint, code });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((message) => message.type === "error");
    if (errors.length > 0) {
      throw new Error(errors.map((message) => `${entryPoint}: ${message.lineNum}:${message.linePos} ${message.message}`).join("\n"));
    }
    return device.createComputePipeline({
      label: entryPoint,
      layout: "auto",
      compute: { module, entryPoint },
    });
  };
  const bind = (pipeline: GPUComputePipeline, resources: GPUBindingResource[], firstBinding = 0) => device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: resources.map((resource, index) => ({ binding: firstBinding + index, resource })),
  });
  const dispatch = (encoder: GPUCommandEncoder, pipeline: GPUComputePipeline, resources: GPUBindingResource[], size: number, firstBinding = 0) => {
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind(pipeline, resources, firstBinding));
    const n = Math.ceil(size / 4);
    pass.dispatchWorkgroups(n, n, n);
    pass.end();
  };
  // Swap after every write, so `read` is the buffer just written for any iteration count.
  const smooth = (encoder: GPUCommandEncoder, level: Level, iterations: number) => {
    for (let iteration = 0; iteration < iterations; iteration++) {
      dispatch(encoder, jacobi, [
        level.pressure.read.createView(),
        level.rhs.createView(),
        level.pressure.write.createView(),
      ], level.size);
      swap(level.pressure);
    }
  };

  const clearScalar = await shader(clearShader, "clear_scalar");
  const clearVector = await shader(clearShader, "clear_vector");
  const advectScalar = await shader(advectShader, "advect_scalar");
  const advectVelocity = await shader(advectShader, "advect_velocity");
  const maccormack = await shader(advectShader, "maccormack");
  const emitScalar = await shader(emitShader, "emit_scalar");
  const emitVelocity = await shader(emitShader, "emit_velocity");
  const divergence = await shader(divergenceShader, "divergence");
  const jacobi = await shader(jacobiShader, "jacobi");
  const residual = await shader(residualShader, "residual");
  const restrict = await shader(restrictShader, "coarsen");
  const prolongate = await shader(prolongateShader, "prolongate");
  const subtract = await shader(gradientShader, "subtract");
  const boundary = await shader(boundaryShader, "boundary");
  const vorticity = await shader(turbulenceShader, "vorticity");
  const confine = await shader(turbulenceShader, "confine");
  const present = await shader(presentShader, "present");

  const makeFields = (velocitySize: number, scalarSize: number): Fields => {
    const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
    const makePair = (label: string, format: GPUTextureFormat, size: number): GridPair => ({
      read: device.createTexture({
        label: `${label} read`,
        size: [size, size, size],
        dimension: "3d",
        format,
        usage,
      }),
      write: device.createTexture({
        label: `${label} write`,
        size: [size, size, size],
        dimension: "3d",
        format,
        usage,
      }),
    });
    const scalar = (label: string, size: number) => device.createTexture({
      label,
      size: [size, size, size],
      dimension: "3d",
      format: "r32float",
      usage,
    });
    // rgba32float scalars: r density, gba density * brush color.
    const created: Fields = {
      velocitySize,
      scalarSize,
      scalars: makePair("scalars", "rgba32float", scalarSize),
      velocity: makePair("velocity", "rgba32float", velocitySize),
      pressure: makePair("pressure", "r32float", velocitySize),
      divergenceGrid: device.createTexture({
        label: "divergence",
        size: [velocitySize, velocitySize, velocitySize],
        dimension: "3d",
        format: "r32float",
        usage,
      }),
      scalarHat: device.createTexture({
        label: "scalar hat",
        size: [scalarSize, scalarSize, scalarSize],
        dimension: "3d",
        format: "rgba32float",
        usage,
      }),
      velocityHat: device.createTexture({
        label: "velocity hat",
        size: [velocitySize, velocitySize, velocitySize],
        dimension: "3d",
        format: "rgba32float",
        usage,
      }),
      coarse: [1, 2, 3].map((shift) => {
        const size = velocitySize >> shift;
        return {
          size,
          pressure: makePair(`pressure ${size}`, "r32float", size),
          rhs: scalar(`rhs ${size}`, size),
        };
      }),
    };
    const encoder = device.createCommandEncoder();
    const clear = (texture: GPUTexture, pipeline: GPUComputePipeline, size: number) => {
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bind(pipeline, [texture.createView()]));
      const n = Math.ceil(size / 4);
      pass.dispatchWorkgroups(n, n, n);
      pass.end();
    };
    clear(created.scalars.read, clearVector, scalarSize);
    clear(created.scalars.write, clearVector, scalarSize);
    clear(created.velocity.read, clearVector, velocitySize);
    clear(created.velocity.write, clearVector, velocitySize);
    clear(created.pressure.read, clearScalar, velocitySize);
    clear(created.pressure.write, clearScalar, velocitySize);
    for (const level of created.coarse) {
      clear(level.pressure.read, clearScalar, level.size);
      clear(level.pressure.write, clearScalar, level.size);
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
    const textures = [
      set.scalars.read, set.scalars.write,
      set.velocity.read, set.velocity.write,
      set.pressure.read, set.pressure.write,
      set.divergenceGrid, set.scalarHat, set.velocityHat,
    ];
    for (const level of set.coarse) {
      textures.push(level.pressure.read, level.pressure.write, level.rhs);
    }
    for (const texture of textures) texture.destroy();
  };

  // Page table, brick pools, and the apron pass. The dense solver does not read these yet.
  await createSparseDomain(device);

  let fields = makeFields(128, 256);
  configureGrid(true);
  let retired = Promise.resolve();
  const retireFields = (old: Fields) => {
    retired = retired.then(async () => {
      await device.queue.onSubmittedWorkDone();
      destroyFields(old);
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
    configureGrid();
    retireFields(previous);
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
  // Orbit around the unit cube at the origin. Pitch stays off ±90° so the basis stays defined.
  let yaw = 0.8;
  let pitch = 0.35;
  let distance = 2.4;
  const pitchLimit = Math.PI / 2 - 0.02;
  canvas.style.touchAction = "none";
  // Screen position of the brush. Middle-drag orbits. Left-hold paints.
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
      yaw -= event.movementX * 0.005;
      pitch = Math.min(pitchLimit, Math.max(-pitchLimit, pitch + event.movementY * 0.005));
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
    distance = Math.min(8, Math.max(0.75, distance * Math.exp(event.deltaY * 0.001)));
  }, { passive: false });
  const linearSampler = device.createSampler({
    label: "density",
    magFilter: "linear",
    minFilter: "linear",
    mipmapFilter: "nearest",
    addressModeU: "clamp-to-edge",
    addressModeV: "clamp-to-edge",
    addressModeW: "clamp-to-edge",
  });

  // Four vec3 uniforms, each padded to 16 bytes: pos, right, up, forward.
  const cameraBuffer = device.createBuffer({
    size: 64,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const cameraValue = new Float32Array(16);
  const writeCamera = () => {
    const cosPitch = Math.cos(pitch);
    const sinPitch = Math.sin(pitch);
    const cosYaw = Math.cos(yaw);
    const sinYaw = Math.sin(yaw);
    const x = distance * cosPitch * sinYaw;
    const y = distance * sinPitch;
    const z = distance * cosPitch * cosYaw;
    const forwardLength = Math.hypot(x, y, z);
    const fx = -x / forwardLength;
    const fy = -y / forwardLength;
    const fz = -z / forwardLength;
    let rx = -fz;
    let ry = 0;
    let rz = fx;
    const rightLength = Math.hypot(rx, ry, rz);
    rx /= rightLength;
    ry /= rightLength;
    rz /= rightLength;
    cameraValue[0] = x;
    cameraValue[1] = y;
    cameraValue[2] = z;
    cameraValue[4] = rx;
    cameraValue[5] = ry;
    cameraValue[6] = rz;
    cameraValue[8] = ry * fz - rz * fy;
    cameraValue[9] = rz * fx - rx * fz;
    cameraValue[10] = rx * fy - ry * fx;
    cameraValue[12] = fx;
    cameraValue[13] = fy;
    cameraValue[14] = fz;
    device.queue.writeBuffer(cameraBuffer, 0, cameraValue);
  };

  // Hit on the view plane through the origin. Matches present.wgsl: ray = forward + right * ndc.x + up * ndc.y.
  const cursorOnPlane = (u: number, v: number) => {
    const aspect = canvas.width / Math.max(canvas.height, 1);
    const ndcX = (u * 2 - 1) * aspect;
    const ndcY = 1 - 2 * v;
    const rx = cameraValue[4];
    const ry = cameraValue[5];
    const rz = cameraValue[6];
    const ux = cameraValue[8];
    const uy = cameraValue[9];
    const uz = cameraValue[10];
    return {
      x: (rx * ndcX + ux * ndcY) * distance,
      y: (ry * ndcX + uy * ndcY) * distance,
      z: (rz * ndcX + uz * ndcY) * distance,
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
    const curr = clipToCube(cursorOnPlane(cursorU, cursorV));
    if (moved) {
      const prev = clipToCube(cursorOnPlane(prevU, prevV));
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

  let last = performance.now();
  let sampleMs = 0;
  let sampleFrames = 0;

  const frame = () => {
    const { scalars, velocity, pressure, divergenceGrid, scalarHat, velocityHat, coarse, velocitySize, scalarSize } = fields;
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(canvas.clientWidth * scale));
    const height = Math.max(1, Math.floor(canvas.clientHeight * scale));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    const wallDt = Math.min(0.05, (performance.now() - last) / 1000);
    writeInjectColor(wallDt);
    writeCamera();
    writeCursorEmitter();
    const cursorSpeed = Math.hypot(emitterValue[8], emitterValue[9], emitterValue[10]);
    const injecting = painting && !orbiting && cursorSpeed > 0;
    emitterValue[3] = Number(radiusInput.value);
    emitterValue[7] = injecting ? 1 : 0;
    emitterValue[11] = Math.min(DOSE_CAP, cursorSpeed * DOSE_PER_SPEED);
    writeEmitter();

    const encoder = device.createCommandEncoder();

    dispatch(encoder, advectScalar, [
      scalars.read.createView(),
      velocity.read.createView(),
      linearSampler,
      scalarHat.createView(),
    ], scalarSize);
    dispatch(encoder, advectVelocity, [
      velocity.read.createView(),
      velocity.write.createView(),
    ], velocitySize, 4);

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

    // Scalar corrector bindings continue at 6.
    dispatch(encoder, maccormack, [
      scalars.read.createView(),
      velocity.read.createView(),
      linearSampler,
      scalarHat.createView(),
      scalars.write.createView(),
    ], scalarSize, 6);

    // Sharpen the ring and wrinkle it at the voxel scale before the emitter
    // adds into the source and the projection removes the extra divergence.
    if (confinement > 0 || curl > 0 || buoyancy !== 0) {
      swap(velocity);
      if (confinement > 0) {
        dispatch(encoder, vorticity, [
          velocity.read.createView(),
          velocityHat.createView(),
        ], velocitySize);
      }
      dispatch(encoder, confine, [
        velocity.read.createView(),
        velocityHat.createView(),
        scalars.write.createView(),
        velocity.write.createView(),
        { buffer: turbulenceBuffer },
        linearSampler,
      ], velocitySize);
    }

    // Read the post-advection field and write the other buffer, so a moving
    // brush can add without the swap putting a stale copy back in front.
    if (injecting) {
      dispatch(encoder, emitScalar, [
        scalars.read.createView(),
        { buffer: emitterBuffer },
        scalars.write.createView(),
      ], scalarSize);
      dispatch(encoder, emitVelocity, [
        velocity.read.createView(),
        { buffer: emitterBuffer },
        velocity.write.createView(),
      ], velocitySize, 3);
    } else {
      swap(scalars);
      swap(velocity);
    }

    // Outflow after advection, forces, and the emitter, before divergence.
    dispatch(encoder, boundary, [
      velocity.read.createView(),
      velocity.write.createView(),
    ], velocitySize);
    swap(velocity);

    dispatch(encoder, divergence, [
      velocity.read.createView(),
      divergenceGrid.createView(),
    ], velocitySize);

    // One V-cycle. The fine pressure keeps last frame's solution; coarser levels solve a correction from zero.
    const levels: Level[] = [
      { size: velocitySize, pressure, rhs: divergenceGrid },
      ...coarse,
    ];
    for (let index = 0; index < levels.length - 1; index++) {
      const level = levels[index];
      const next = levels[index + 1];
      smooth(encoder, level, SMOOTH_STEPS);
      dispatch(encoder, residual, [
        level.pressure.read.createView(),
        level.rhs.createView(),
        level.pressure.write.createView(),
      ], level.size);
      dispatch(encoder, restrict, [
        level.pressure.write.createView(),
        next.rhs.createView(),
      ], next.size);
      dispatch(encoder, clearScalar, [next.pressure.read.createView()], next.size);
    }
    smooth(encoder, levels[levels.length - 1], COARSE_STEPS);
    for (let index = levels.length - 2; index >= 0; index--) {
      const level = levels[index];
      const next = levels[index + 1];
      dispatch(encoder, prolongate, [
        level.pressure.read.createView(),
        next.pressure.read.createView(),
        level.pressure.write.createView(),
      ], level.size);
      swap(level.pressure);
      smooth(encoder, level, SMOOTH_STEPS);
    }

    dispatch(encoder, subtract, [
      velocity.read.createView(),
      pressure.read.createView(),
      velocity.write.createView(),
    ], velocitySize);
    swap(velocity);

    dispatch(encoder, boundary, [
      velocity.read.createView(),
      velocity.write.createView(),
    ], velocitySize);
    swap(velocity);

    const drawPass = encoder.beginComputePass();
    drawPass.setPipeline(present);
    drawPass.setBindGroup(0, bind(present, [
      context.getCurrentTexture().createView(),
      scalars.read.createView(),
      linearSampler,
      { buffer: cameraBuffer },
    ]));
    drawPass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
    drawPass.end();

    device.queue.submit([encoder.finish()]);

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
