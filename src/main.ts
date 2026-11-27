import advectShader from "./advect.wgsl?raw";
import clearShader from "./clear.wgsl?raw";
import divergenceShader from "./divergence.wgsl?raw";
import emitShader from "./emit.wgsl?raw";
import gradientShader from "./gradient.wgsl?raw";
import jacobiShader from "./jacobi.wgsl?raw";
import presentShader from "./present.wgsl?raw";

const RESOLUTIONS = [64, 128, 256, 384, 512];
const PRESSURE_ITERATIONS = 30;

const canvas = document.querySelector("canvas");
const stats = document.querySelector("#stats");
const sliceInput = document.querySelector<HTMLInputElement>("#slice");
const sliceLabel = document.querySelector("#slice-label");
const modeLabel = document.querySelector("#mode");
const resolution = document.querySelector("#resolution");
const resolutionError = document.querySelector("#resolution-error");
if (!canvas || !stats || !sliceInput || !sliceLabel || !modeLabel || !resolution || !resolutionError) {
  throw new Error("Missing canvas, #stats, #slice, #mode, or #resolution.");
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

try {
  const adapter = await navigator.gpu?.requestAdapter();
  const device = await adapter?.requestDevice();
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

  const clearScalar = await shader(clearShader, "clear_scalar");
  const clearVector = await shader(clearShader, "clear_vector");
  const advect = await shader(advectShader, "advect");
  const maccormack = await shader(advectShader, "maccormack");
  const emit = await shader(emitShader, "emit");
  const divergence = await shader(divergenceShader, "divergence");
  const jacobi = await shader(jacobiShader, "jacobi");
  const subtract = await shader(gradientShader, "subtract");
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
  };
  const makeFields = (grid: number): Fields => {
    const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
    const makePair = (label: string, format: GPUTextureFormat): GridPair => ({
      read: device.createTexture({
        label: `${label} read`,
        size: [grid, grid, grid],
        dimension: "3d",
        format,
        usage,
      }),
      write: device.createTexture({
        label: `${label} write`,
        size: [grid, grid, grid],
        dimension: "3d",
        format,
        usage,
      }),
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
    };
    const encoder = device.createCommandEncoder();
    const clear = (texture: GPUTexture, pipeline: GPUComputePipeline) => {
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bind(pipeline, [texture.createView()]));
      const n = Math.ceil(grid / 4);
      pass.dispatchWorkgroups(n, n, n);
      pass.end();
    };
    clear(created.density.read, clearScalar);
    clear(created.density.write, clearScalar);
    clear(created.velocity.read, clearVector);
    clear(created.velocity.write, clearVector);
    clear(created.pressure.read, clearScalar);
    clear(created.pressure.write, clearScalar);
    device.queue.submit([encoder.finish()]);
    return created;
  };

  const emitterBuffer = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const emitterValue = new Float32Array(4);
  const showResolution = (grid: number) => {
    for (const button of resolution.querySelectorAll("button")) {
      button.classList.toggle("active", Number(button.dataset.grid) === grid);
    }
  };
  const configureGrid = (grid: number) => {
    sliceInput.max = String(grid - 1);
    sliceInput.value = String(grid >> 1);
    sliceLabel.textContent = sliceInput.value;
    emitterValue[0] = grid / 2;
    emitterValue[1] = (grid * 10) / 64;
    emitterValue[2] = grid / 2;
    emitterValue[3] = grid / 8;
    device.queue.writeBuffer(emitterBuffer, 0, emitterValue);
    showResolution(grid);
    resolutionError.textContent = "";
  };

  let fields = makeFields(RESOLUTIONS[0]);
  configureGrid(fields.grid);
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

  const viewBuffer = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const viewValue = new Uint32Array([Number(sliceInput.value), mode]);

  let last = performance.now();
  let sampleMs = 0;
  let sampleFrames = 0;

  const frame = () => {
    const { density, velocity, pressure, divergenceGrid, densityHat, velocityHat, grid } = fields;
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

    for (let iteration = 0; iteration < PRESSURE_ITERATIONS; iteration++) {
      const jacobiPass = encoder.beginComputePass();
      jacobiPass.setPipeline(jacobi);
      jacobiPass.setBindGroup(0, bind(jacobi, [
        pressure.read.createView(),
        divergenceView,
        pressure.write.createView(),
      ]));
      jacobiPass.dispatchWorkgroups(groups, groups, groups);
      jacobiPass.end();
      swap(pressure);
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

    viewValue[0] = Number(sliceInput.value);
    viewValue[1] = mode;
    device.queue.writeBuffer(viewBuffer, 0, viewValue);

    const drawPass = encoder.beginComputePass();
    drawPass.setPipeline(present);
    drawPass.setBindGroup(0, bind(present, [
      context.getCurrentTexture().createView(),
      density.read.createView(),
      velocity.read.createView(),
      pressure.read.createView(),
      { buffer: viewBuffer },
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
