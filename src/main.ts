import advectShader from "./advect.wgsl?raw";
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

const RESOLUTIONS = [64, 128, 256, 384, 512];
const SMOOTH_STEPS = 4;
const COARSE_STEPS = 20;
// Matches DT in advect.wgsl. Forces and the noise clock advance by one fluid step per frame.
const DT = 0.5;

const canvas = document.querySelector("canvas");
const stats = document.querySelector("#stats");
const sliceInput = document.querySelector<HTMLInputElement>("#slice");
const sliceLabel = document.querySelector("#slice-label");
const radiusInput = document.querySelector<HTMLInputElement>("#radius");
const radiusLabel = document.querySelector("#radius-label");
const confineInput = document.querySelector<HTMLInputElement>("#confine");
const confineLabel = document.querySelector("#confine-label");
const curlInput = document.querySelector<HTMLInputElement>("#curl");
const curlLabel = document.querySelector("#curl-label");
const modeLabel = document.querySelector("#mode");
const resolution = document.querySelector("#resolution");
const resolutionError = document.querySelector("#resolution-error");
if (!canvas || !stats || !sliceInput || !sliceLabel || !radiusInput || !radiusLabel || !confineInput || !confineLabel || !curlInput || !curlLabel || !modeLabel || !resolution || !resolutionError) {
  throw new Error("Missing canvas, #stats, #slice, #radius, #confine, #curl, #mode, or #resolution.");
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

sliceInput.min = "0";
sliceInput.addEventListener("input", () => {
  sliceLabel.textContent = sliceInput.value;
});

type GridPair = { read: GPUTexture; write: GPUTexture };
type Level = { size: number; pressure: GridPair; rhs: GPUTexture };

try {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error("WebGPU is not available.");
  if (!adapter.features.has("float32-filterable")) {
    throw new Error("float32-filterable is not available.");
  }
  const device = await adapter.requestDevice({
    requiredFeatures: ["float32-filterable"],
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
    grid: number;
    density: GridPair;
    velocity: GridPair;
    pressure: GridPair;
    divergenceGrid: GPUTexture;
    densityHat: GPUTexture;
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
  const dispatch = (encoder: GPUCommandEncoder, pipeline: GPUComputePipeline, resources: GPUBindingResource[], size: number) => {
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind(pipeline, resources));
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
  const advect = await shader(advectShader, "advect");
  const maccormack = await shader(advectShader, "maccormack");
  const emit = await shader(emitShader, "emit");
  const divergence = await shader(divergenceShader, "divergence");
  const jacobi = await shader(jacobiShader, "jacobi");
  const residual = await shader(residualShader, "residual");
  const restrict = await shader(restrictShader, "coarsen");
  const prolongate = await shader(prolongateShader, "prolongate");
  const subtract = await shader(gradientShader, "subtract");
  const vorticity = await shader(turbulenceShader, "vorticity");
  const confine = await shader(turbulenceShader, "confine");
  const present = await shader(presentShader, "present");

  const destroyFields = (current: Fields) => {
    current.density.read.destroy();
    current.density.write.destroy();
    current.velocity.read.destroy();
    current.velocity.write.destroy();
    current.pressure.read.destroy();
    current.pressure.write.destroy();
    current.divergenceGrid.destroy();
    current.densityHat.destroy();
    current.velocityHat.destroy();
    for (const level of current.coarse) {
      level.pressure.read.destroy();
      level.pressure.write.destroy();
      level.rhs.destroy();
    }
  };
  const makeFields = (grid: number): Fields => {
    const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
    const makePair = (label: string, format: GPUTextureFormat, size = grid): GridPair => ({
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
    const created: Fields = {
      grid,
      density: makePair("density", "r32float"),
      velocity: makePair("velocity", "rgba32float"),
      pressure: makePair("pressure", "r32float"),
      divergenceGrid: device.createTexture({
        label: "divergence",
        size: [grid, grid, grid],
        dimension: "3d",
        format: "r32float",
        usage,
      }),
      densityHat: device.createTexture({
        label: "density hat",
        size: [grid, grid, grid],
        dimension: "3d",
        format: "r32float",
        usage,
      }),
      velocityHat: device.createTexture({
        label: "velocity hat",
        size: [grid, grid, grid],
        dimension: "3d",
        format: "rgba32float",
        usage,
      }),
      coarse: [1, 2, 3].map((shift) => {
        const size = grid >> shift;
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
    clear(created.density.read, clearScalar, grid);
    clear(created.density.write, clearScalar, grid);
    clear(created.velocity.read, clearVector, grid);
    clear(created.velocity.write, clearVector, grid);
    clear(created.pressure.read, clearScalar, grid);
    clear(created.pressure.write, clearScalar, grid);
    for (const level of created.coarse) {
      clear(level.pressure.read, clearScalar, level.size);
      clear(level.pressure.write, clearScalar, level.size);
    }
    device.queue.submit([encoder.finish()]);
    return created;
  };

  const turbulenceBuffer = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const turbulenceValue = new Float32Array(4);
  let simTime = 0;
  const showTune = (input: HTMLInputElement, label: Element) => {
    label.textContent = Number(input.value).toFixed(2);
  };
  showTune(confineInput, confineLabel);
  showTune(curlInput, curlLabel);
  confineInput.addEventListener("input", () => showTune(confineInput, confineLabel));
  curlInput.addEventListener("input", () => showTune(curlInput, curlLabel));

  const emitterBuffer = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const emitterValue = new Float32Array(4);
  let radiusFraction = 1 / 8;
  const writeEmitter = () => {
    device.queue.writeBuffer(emitterBuffer, 0, emitterValue);
  };
  const showResolution = (grid: number) => {
    for (const button of resolution.querySelectorAll("button")) {
      button.classList.toggle("active", Number(button.dataset.grid) === grid);
    }
  };
  const configureGrid = (grid: number) => {
    sliceInput.max = String(grid - 1);
    sliceInput.value = String(grid >> 1);
    sliceLabel.textContent = sliceInput.value;
    const radiusMax = Math.max(1, grid >> 1);
    const radius = Math.min(radiusMax, Math.max(1, Math.round(radiusFraction * grid)));
    radiusInput.max = String(radiusMax);
    radiusInput.value = String(radius);
    radiusLabel.textContent = radiusInput.value;
    emitterValue[0] = grid / 2;
    emitterValue[1] = (grid * 10) / 64;
    emitterValue[2] = Number(sliceInput.value);
    emitterValue[3] = radius;
    writeEmitter();
    showResolution(grid);
    resolutionError.textContent = "";
  };

  let fields = makeFields(RESOLUTIONS[0]);
  configureGrid(fields.grid);
  sliceInput.addEventListener("input", () => {
    emitterValue[2] = Number(sliceInput.value);
    writeEmitter();
  });
  radiusInput.addEventListener("input", () => {
    const radius = Number(radiusInput.value);
    radiusFraction = radius / fields.grid;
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
  canvas.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if ((event.buttons & 1) !== 0) {
      yaw -= event.movementX * 0.005;
      pitch = Math.min(pitchLimit, Math.max(-pitchLimit, pitch + event.movementY * 0.005));
      return;
    }
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const grid = fields.grid;
    const u = (event.clientX - rect.left) / rect.width;
    const v = (event.clientY - rect.top) / rect.height;
    emitterValue[0] = Math.min(grid - 1, Math.max(0, u * grid));
    emitterValue[1] = Math.min(grid - 1, Math.max(0, (1 - v) * grid));
    emitterValue[2] = Number(sliceInput.value);
    writeEmitter();
  });
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    distance = Math.min(8, Math.max(0.75, distance * Math.exp(event.deltaY * 0.001)));
  }, { passive: false });
  resolution.addEventListener("click", (event) => {
    if (!(event.target instanceof Element)) return;
    const button = event.target.closest("button");
    if (!button || !resolution.contains(button)) return;
    const grid = Number(button.dataset.grid);
    if (!RESOLUTIONS.includes(grid) || grid === fields.grid) return;
    try {
      const next = makeFields(grid);
      destroyFields(fields);
      fields = next;
      configureGrid(grid);
    } catch (error) {
      resolutionError.textContent = error instanceof Error ? error.message : String(error);
    }
  });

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

  let last = performance.now();
  let sampleMs = 0;
  let sampleFrames = 0;

  const frame = () => {
    const { density, velocity, pressure, divergenceGrid, densityHat, velocityHat, coarse, grid } = fields;
    const groups = Math.ceil(grid / 4);
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(canvas.clientWidth * scale));
    const height = Math.max(1, Math.floor(canvas.clientHeight * scale));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    const encoder = device.createCommandEncoder();

    const advectPass = encoder.beginComputePass();
    advectPass.setPipeline(advect);
    advectPass.setBindGroup(0, bind(advect, [
      density.read.createView(),
      velocity.read.createView(),
      densityHat.createView(),
      velocityHat.createView(),
    ]));
    advectPass.dispatchWorkgroups(groups, groups, groups);
    advectPass.end();

    const confinement = Number(confineInput.value);
    const curl = Number(curlInput.value);
    turbulenceValue[0] = confinement;
    turbulenceValue[1] = curl;
    turbulenceValue[2] = simTime;
    turbulenceValue[3] = DT;
    simTime += DT;
    device.queue.writeBuffer(turbulenceBuffer, 0, turbulenceValue);

    // Predictor bindings are 0-3; the corrector continues at 4.
    const maccormackPass = encoder.beginComputePass();
    maccormackPass.setPipeline(maccormack);
    maccormackPass.setBindGroup(0, bind(maccormack, [
      density.read.createView(),
      velocity.read.createView(),
      densityHat.createView(),
      velocityHat.createView(),
      density.write.createView(),
      velocity.write.createView(),
    ], 4));
    maccormackPass.dispatchWorkgroups(groups, groups, groups);
    maccormackPass.end();

    // Sharpen the ring and wrinkle it at the voxel scale before the emitter
    // overwrites the source and the projection removes the extra divergence.
    if (confinement > 0 || curl > 0) {
      swap(velocity);
      if (confinement > 0) {
        dispatch(encoder, vorticity, [
          velocity.read.createView(),
          velocityHat.createView(),
        ], grid);
      }
      dispatch(encoder, confine, [
        velocity.read.createView(),
        velocityHat.createView(),
        density.write.createView(),
        velocity.write.createView(),
        { buffer: turbulenceBuffer },
      ], grid);
    }

    const emitPass = encoder.beginComputePass();
    emitPass.setPipeline(emit);
    emitPass.setBindGroup(0, bind(emit, [
      density.write.createView(),
      velocity.write.createView(),
      { buffer: emitterBuffer },
    ]));
    emitPass.dispatchWorkgroups(groups, groups, groups);
    emitPass.end();

    swap(density);
    swap(velocity);

    const divergenceView = divergenceGrid.createView();
    const divergencePass = encoder.beginComputePass();
    divergencePass.setPipeline(divergence);
    divergencePass.setBindGroup(0, bind(divergence, [
      velocity.read.createView(),
      divergenceView,
    ]));
    divergencePass.dispatchWorkgroups(groups, groups, groups);
    divergencePass.end();

    // One V-cycle. The fine pressure keeps last frame's solution; coarser levels solve a correction from zero.
    const levels: Level[] = [
      { size: grid, pressure, rhs: divergenceGrid },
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

    const gradientPass = encoder.beginComputePass();
    gradientPass.setPipeline(subtract);
    gradientPass.setBindGroup(0, bind(subtract, [
      velocity.read.createView(),
      pressure.read.createView(),
      velocity.write.createView(),
    ]));
    gradientPass.dispatchWorkgroups(groups, groups, groups);
    gradientPass.end();
    swap(velocity);

    writeCamera();

    const drawPass = encoder.beginComputePass();
    drawPass.setPipeline(present);
    drawPass.setBindGroup(0, bind(present, [
      context.getCurrentTexture().createView(),
      density.read.createView(),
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
