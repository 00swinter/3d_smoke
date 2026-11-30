import advectShader from "./advect.wgsl?raw";
import boundaryShader from "./boundary.wgsl?raw";
import divergenceShader from "./divergence.wgsl?raw";
import emitShader from "./emit.wgsl?raw";
import gradientShader from "./gradient.wgsl?raw";
import jacobiShader from "./jacobi.wgsl?raw";
import occupancyShader from "./occupancy.wgsl?raw";
import presentShader from "./present.wgsl?raw";
import turbulenceShader from "./turbulence.wgsl?raw";
import {
  BRICK_CAPACITY,
  PAGE_RESOLUTION,
  VIRTUAL_RESOLUTION,
  VOXEL_SIZE_METERS,
  createSparseDomain,
  dispatchUpdateAprons,
  sparseMapSource,
  swapPool,
} from "./sparse";

const PRESSURE_STEPS = 12;
// GPU timestamp brackets. "forces" includes emit and the boundary before
// projection. "present" includes the light bake and the raymarch.
const GPU_STAGE_NAMES = ["occupancy", "advect", "forces", "pressure", "present"] as const;
const GPU_STAMP_COUNT = GPU_STAGE_NAMES.length + 1;
const GPU_STAMP_BYTES = GPU_STAMP_COUNT * 8;
const DT = 0.5;
const INJECT_GAIN = 0.48;
const DOSE_PER_SPEED = 0.32;
const DOSE_CAP = 3.0;
const HUE_TURNS_PER_SEC = 0.65;
const INJECT_SATURATION = 0.9;
const BURST_DURATION_FRAMES = 14;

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
const profileLabel = document.querySelector("#profile");
const radiusInput = document.querySelector<HTMLInputElement>("#radius");
const radiusLabel = document.querySelector("#radius-label");
const confineInput = document.querySelector<HTMLInputElement>("#confine");
const confineLabel = document.querySelector("#confine-label");
const curlInput = document.querySelector<HTMLInputElement>("#curl");
const curlLabel = document.querySelector("#curl-label");
const buoyancyInput = document.querySelector<HTMLInputElement>("#buoyancy");
const buoyancyLabel = document.querySelector("#buoyancy-label");
const burstButton = document.querySelector<HTMLButtonElement>("#burst-button");
const expansionInput = document.querySelector<HTMLInputElement>("#expansion");
const expansionLabel = document.querySelector("#expansion-label");
const modeLabel = document.querySelector("#mode");
const wireInput = document.querySelector<HTMLInputElement>("#wire-bricks");
const smokeInput = document.querySelector<HTMLInputElement>("#smoke-debug");
const brickCountLabel = document.querySelector("#brick-count");
const domainLabel = document.querySelector("#domain-label");

if (
  !canvas || !stats || !profileLabel || !radiusInput || !radiusLabel ||
  !confineInput || !confineLabel || !curlInput || !curlLabel ||
  !buoyancyInput || !buoyancyLabel || !burstButton ||
  !expansionInput || !expansionLabel || !modeLabel ||
  !wireInput || !smokeInput || !brickCountLabel || !domainLabel
) {
  throw new Error("Missing required HUD elements.");
}
domainLabel.textContent =
  `virtual ${VIRTUAL_RESOLUTION}³ · page ${PAGE_RESOLUTION}³ · pool ${BRICK_CAPACITY} × 10³ · Δx ${VOXEL_SIZE_METERS}m`;

const MODE_NAMES = ["density", "velocity", "pressure"];
let mode = 1;
const showMode = () => {
  modeLabel.textContent = `${mode} ${MODE_NAMES[mode - 1]}`;
};
showMode();

try {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error("WebGPU is not available.");
  if (adapter.limits.maxComputeInvocationsPerWorkgroup < 1000) {
    throw new Error(
      `This GPU allows ${adapter.limits.maxComputeInvocationsPerWorkgroup} invocations per workgroup. The 10³ apron pass needs 1000.`,
    );
  }
  if (!adapter.features.has("texture-formats-tier2")) {
    throw new Error("texture-formats-tier2 is not available.");
  }

  const requiredFeatures: GPUFeatureName[] = ["texture-formats-tier2" as GPUFeatureName];
  if (adapter.features.has("float32-filterable")) {
    requiredFeatures.push("float32-filterable");
  }
  if (adapter.features.has("timestamp-query" as GPUFeatureName)) {
    requiredFeatures.push("timestamp-query" as GPUFeatureName);
  }

  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits: {
      maxComputeInvocationsPerWorkgroup: 1000,
    },
  });
  device.addEventListener("uncapturederror", (event) => console.error(event.error));

  const context = canvas.getContext("webgpu");
  if (!context) throw new Error("Could not create a WebGPU context.");
  context.configure({
    device,
    format: "rgba8unorm",
    alphaMode: "opaque",
    usage: GPUTextureUsage.STORAGE_BINDING,
  });

  const compileSparseModule = async (label: string, body: string) => {
    const code = `${sparseMapSource}\n${body}`;
    const module = device.createShaderModule({ label, code });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((message) => message.type === "error");
    if (errors.length > 0) {
      throw new Error(
        errors.map((message) => `${label}: ${message.lineNum}:${message.linePos} ${message.message}`).join("\n"),
      );
    }
    return module;
  };

  const makePipeline = (module: GPUShaderModule, entryPoint: string) =>
    device.createComputePipeline({
      label: entryPoint,
      layout: "auto",
      compute: { module, entryPoint },
    });

  const [
    occupancyMod,
    emitMod,
    advectMod,
    turbulenceMod,
    boundaryMod,
    divergenceMod,
    jacobiMod,
    gradientMod,
    presentMod,
  ] = await Promise.all([
    compileSparseModule("occupancy", occupancyShader),
    compileSparseModule("emit", emitShader),
    compileSparseModule("advect", advectShader),
    compileSparseModule("turbulence", turbulenceShader),
    compileSparseModule("boundary", boundaryShader),
    compileSparseModule("divergence", divergenceShader),
    compileSparseModule("jacobi", jacobiShader),
    compileSparseModule("gradient", gradientShader),
    compileSparseModule("present", presentShader),
  ]);

  const evaluateAndRecycle = makePipeline(occupancyMod, "evaluate_and_recycle");
  const beginAllocate = makePipeline(occupancyMod, "begin_allocate");
  const dilateBricks = makePipeline(occupancyMod, "dilate_bricks");
  const seedEmitterBricks = makePipeline(occupancyMod, "seed_emitter_bricks");
  const finishAllocate = makePipeline(occupancyMod, "finish_allocate");
  const clearNewBricks = makePipeline(occupancyMod, "clear_new_bricks");

  const emitScalar = makePipeline(emitMod, "emit_scalar");
  const emitVelocity = makePipeline(emitMod, "emit_velocity");

  const advectVelocity = makePipeline(advectMod, "advect_velocity");
  const advectScalar = makePipeline(advectMod, "advect_scalar");
  const maccormack = makePipeline(advectMod, "maccormack");

  const vorticity = makePipeline(turbulenceMod, "vorticity");
  const confine = makePipeline(turbulenceMod, "confine");

  const boundary = makePipeline(boundaryMod, "boundary");
  const divergence = makePipeline(divergenceMod, "divergence");
  const jacobi = makePipeline(jacobiMod, "jacobi");
  const subtract = makePipeline(gradientMod, "subtract");
  const bakeLight = makePipeline(presentMod, "bake_light");
  const present = makePipeline(presentMod, "present");

  const sparse = await createSparseDomain(device);
  const pageTableView = sparse.pageTable.createView();

  const beginTimedPass = (
    encoder: GPUCommandEncoder,
    timestampWrites?: GPUComputePassTimestampWrites,
  ) => encoder.beginComputePass(timestampWrites ? { timestampWrites } : undefined);

  const dispatchIndirect = (
    encoder: GPUCommandEncoder,
    pipeline: GPUComputePipeline,
    indirectBuffer: GPUBuffer,
    entries: GPUBindGroupEntry[],
    timestampWrites?: GPUComputePassTimestampWrites,
  ) => {
    const pass = beginTimedPass(encoder, timestampWrites);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries,
    }));
    pass.dispatchWorkgroupsIndirect(indirectBuffer, 0);
    pass.end();
  };

  const dispatchFixed = (
    encoder: GPUCommandEncoder,
    pipeline: GPUComputePipeline,
    gx: number,
    gy: number,
    gz: number,
    entries: GPUBindGroupEntry[],
    timestampWrites?: GPUComputePassTimestampWrites,
  ) => {
    const pass = beginTimedPass(encoder, timestampWrites);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries,
    }));
    pass.dispatchWorkgroups(gx, gy, gz);
    pass.end();
  };

  const turbulenceBuffer = device.createBuffer({
    label: "turbulence",
    size: 32,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const turbulenceValue = new Float32Array(8);
  let simTime = 0;

  const showTune = (input: HTMLInputElement, label: Element, digits = 2) => {
    label.textContent = Number(input.value).toFixed(digits);
  };
  showTune(radiusInput, radiusLabel, 0);
  showTune(confineInput, confineLabel);
  showTune(curlInput, curlLabel);
  showTune(buoyancyInput, buoyancyLabel);
  showTune(expansionInput, expansionLabel);

  radiusInput.addEventListener("input", () => showTune(radiusInput, radiusLabel, 0));
  confineInput.addEventListener("input", () => showTune(confineInput, confineLabel));
  curlInput.addEventListener("input", () => showTune(curlInput, curlLabel));
  buoyancyInput.addEventListener("input", () => showTune(buoyancyInput, buoyancyLabel));
  expansionInput.addEventListener("input", () => showTune(expansionInput, expansionLabel));

  // 28 floats = 112 bytes matching struct Emitter in sparse.wgsl.
  const emitterBuffer = device.createBuffer({
    label: "emitter",
    size: 112,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const emitterValue = new Float32Array(28);
  emitterValue[0] = VIRTUAL_RESOLUTION * 0.5;
  emitterValue[1] = VIRTUAL_RESOLUTION * 0.5;
  emitterValue[2] = VIRTUAL_RESOLUTION * 0.5;
  emitterValue[3] = Number(radiusInput.value);
  emitterValue[24] = emitterValue[0];
  emitterValue[25] = emitterValue[1];
  emitterValue[26] = emitterValue[2];

  let injectHue = Math.random();
  const writeInjectColor = (dt: number) => {
    injectHue = (injectHue + dt * HUE_TURNS_PER_SEC) % 1;
    const [r, g, b] = hsvToRgb(injectHue, INJECT_SATURATION, 1);
    emitterValue[8] = r;
    emitterValue[9] = g;
    emitterValue[10] = b;
  };
  writeInjectColor(0);

  // Active thermal explosion burst state.
  let burstFramesLeft = 0;
  let burstCenter: [number, number, number] = [256, 200, 256];
  let burstRadius = 38;
  let burstColor: [number, number, number] = [1.0, 0.52, 0.14];

  let yaw = 0.8;
  let pitch = 0.35;
  let distance = 2.4;
  let targetX = 0;
  let targetY = 0;
  let targetZ = 0;
  const pitchLimit = Math.PI / 2 - 0.02;
  canvas.style.touchAction = "none";

  let cursorU = 0.5;
  let cursorV = 0.5;
  let prevU = 0.5;
  let prevV = 0.5;
  let pointerSeen = false;
  let placeBrush = false;
  let painting = false;
  let orbiting = false;

  const cameraBuffer = device.createBuffer({
    label: "camera",
    size: 64,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const cameraValue = new Float32Array(16);

  const debugBuffer = device.createBuffer({
    label: "debug view",
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const debugValue = new Uint32Array(4);

  const writeCamera = () => {
    const cosPitch = Math.cos(pitch);
    const sinPitch = Math.sin(pitch);
    const cosYaw = Math.cos(yaw);
    const sinYaw = Math.sin(yaw);
    const ox = distance * cosPitch * sinYaw;
    const oy = distance * sinPitch;
    const oz = distance * cosPitch * cosYaw;
    const x = targetX + ox;
    const y = targetY + oy;
    const z = targetZ + oz;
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
  writeCamera();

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
      x: targetX + (rx * ndcX + ux * ndcY) * distance,
      y: targetY + (ry * ndcX + uy * ndcY) * distance,
      z: targetZ + (rz * ndcX + uz * ndcY) * distance,
    };
  };

  // Slide the look-at point in the view plane so the scene follows the cursor.
  const panCamera = (dx: number, dy: number) => {
    const scale = (distance * 2) / Math.max(canvas.clientHeight, 1);
    const rx = cameraValue[4];
    const ry = cameraValue[5];
    const rz = cameraValue[6];
    const ux = cameraValue[8];
    const uy = cameraValue[9];
    const uz = cameraValue[10];
    targetX += (-rx * dx + ux * dy) * scale;
    targetY += (-ry * dx + uy * dy) * scale;
    targetZ += (-rz * dx + uz * dy) * scale;
  };

  const clipToCube = (point: { x: number; y: number; z: number }) => {
    let scale = 1;
    const ax = Math.abs(point.x);
    const ay = Math.abs(point.y);
    const az = Math.abs(point.z);
    if (ax > 0.44) scale = Math.min(scale, 0.44 / ax);
    if (ay > 0.44) scale = Math.min(scale, 0.44 / ay);
    if (az > 0.44) scale = Math.min(scale, 0.44 / az);
    return { x: point.x * scale, y: point.y * scale, z: point.z * scale };
  };

  const toVirtualVoxel = (world: number) =>
    Math.min(VIRTUAL_RESOLUTION - 8, Math.max(8, (world + 0.5) * VIRTUAL_RESOLUTION));

  const triggerBurst = (atCursor: boolean) => {
    if (atCursor && pointerSeen) {
      const pt = clipToCube(cursorOnPlane(cursorU, cursorV));
      burstCenter = [toVirtualVoxel(pt.x), toVirtualVoxel(pt.y), toVirtualVoxel(pt.z)];
    } else {
      burstCenter = [VIRTUAL_RESOLUTION * 0.5, VIRTUAL_RESOLUTION * 0.36, VIRTUAL_RESOLUTION * 0.5];
    }
    burstRadius = Math.max(16, Number(radiusInput.value) * 1.35);
    const warmHue = (injectHue + 0.08) % 1;
    burstColor = hsvToRgb(warmHue, 0.85, 1.0);
    burstFramesLeft = BURST_DURATION_FRAMES;
  };

  burstButton.addEventListener("click", () => triggerBurst(false));
  window.addEventListener("keydown", (event) => {
    if (event.key === "1" || event.key === "2" || event.key === "3") {
      mode = Number(event.key);
      showMode();
      return;
    }
    if (event.code === "Space") {
      event.preventDefault();
      triggerBurst(pointerSeen);
    }
  });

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

  canvas.addEventListener("contextmenu", (event) => event.preventDefault());
  canvas.addEventListener("pointerdown", (event) => {
    if (event.button === 1) {
      event.preventDefault();
      orbiting = true;
      try { canvas.setPointerCapture(event.pointerId); } catch {}
      return;
    }
    if (event.button === 2) {
      event.preventDefault();
      placeAt(event);
      triggerBurst(true);
      return;
    }
    if (event.button !== 0) return;
    placeAt(event);
    painting = true;
    try { canvas.setPointerCapture(event.pointerId); } catch {}
  });

  canvas.addEventListener("pointermove", (event) => {
    if ((event.buttons & 4) !== 0) {
      if (event.shiftKey) {
        panCamera(event.movementX, event.movementY);
      } else {
        yaw -= event.movementX * 0.005;
        pitch = Math.min(pitchLimit, Math.max(-pitchLimit, pitch + event.movementY * 0.005));
      }
      return;
    }
    const uv = pointerUv(event);
    if (!uv) return;
    if (!pointerSeen) {
      prevU = uv.u;
      prevV = uv.v;
      pointerSeen = true;
      placeBrush = true;
    }
    cursorU = uv.u;
    cursorV = uv.v;
  });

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
    distance = Math.min(8, Math.max(0.04, distance * Math.exp(event.deltaY * 0.001)));
  }, { passive: false });

  const linearSampler = device.createSampler({
    label: "linear pool sampler",
    magFilter: "linear",
    minFilter: "linear",
    mipmapFilter: "nearest",
    addressModeU: "clamp-to-edge",
    addressModeV: "clamp-to-edge",
    addressModeW: "clamp-to-edge",
  });

  const updateCursorAndBurstUniforms = () => {
    emitterValue[3] = Number(radiusInput.value);

    if (orbiting || !painting) {
      emitterValue[4] = 0;
      emitterValue[5] = 0;
      emitterValue[6] = 0;
      emitterValue[7] = 0;
      emitterValue[11] = 0;
    } else {
      const moved = cursorU !== prevU || cursorV !== prevV;
      if (!placeBrush && !moved) {
        emitterValue[4] = 0;
        emitterValue[5] = 0;
        emitterValue[6] = 0;
        emitterValue[7] = 0;
        emitterValue[11] = 0;
      } else {
        const curr = clipToCube(cursorOnPlane(cursorU, cursorV));
        const currX = toVirtualVoxel(curr.x);
        const currY = toVirtualVoxel(curr.y);
        const currZ = toVirtualVoxel(curr.z);
        if (moved) {
          const prev = clipToCube(cursorOnPlane(prevU, prevV));
          const voxelsPerTime = (VIRTUAL_RESOLUTION / DT) * INJECT_GAIN;
          emitterValue[4] = (curr.x - prev.x) * voxelsPerTime;
          emitterValue[5] = (curr.y - prev.y) * voxelsPerTime;
          emitterValue[6] = (curr.z - prev.z) * voxelsPerTime;
          emitterValue[24] = toVirtualVoxel(prev.x);
          emitterValue[25] = toVirtualVoxel(prev.y);
          emitterValue[26] = toVirtualVoxel(prev.z);
        } else {
          emitterValue[4] = 0;
          emitterValue[5] = 0;
          emitterValue[6] = 0;
          emitterValue[24] = currX;
          emitterValue[25] = currY;
          emitterValue[26] = currZ;
        }
        placeBrush = false;
        emitterValue[0] = currX;
        emitterValue[1] = currY;
        emitterValue[2] = currZ;
        prevU = cursorU;
        prevV = cursorV;

        const cursorSpeed = Math.hypot(emitterValue[4], emitterValue[5], emitterValue[6]);
        const activeStroke = cursorSpeed > 0;
        emitterValue[7] = activeStroke ? Math.min(DOSE_CAP, cursorSpeed * DOSE_PER_SPEED) : 0;
        emitterValue[11] = activeStroke ? 1 : 0;
      }
    }

    if (burstFramesLeft > 0) {
      const phase = burstFramesLeft / BURST_DURATION_FRAMES;
      const strength = Number(expansionInput.value);
      emitterValue[12] = burstCenter[0];
      emitterValue[13] = burstCenter[1];
      emitterValue[14] = burstCenter[2];
      emitterValue[15] = burstRadius * (1.0 + (1.0 - phase) * 0.35);
      emitterValue[16] = burstColor[0];
      emitterValue[17] = burstColor[1];
      emitterValue[18] = burstColor[2];
      emitterValue[19] = strength * phase * phase;
      emitterValue[20] = 1.65 * phase;
      burstFramesLeft -= 1;
    } else {
      emitterValue[19] = 0;
      emitterValue[20] = 0;
    }
    emitterValue[21] = simTime;

    device.queue.writeBuffer(emitterBuffer, 0, emitterValue);
  };

  const gpuTimestamps = device.features.has("timestamp-query" as GPUFeatureName);
  const gpuQuerySet = gpuTimestamps
    ? device.createQuerySet({ label: "timestamps", type: "timestamp", count: GPU_STAMP_COUNT })
    : undefined;
  const gpuResolveBuffer = gpuTimestamps
    ? device.createBuffer({
      label: "timestamp resolve",
      size: GPU_STAMP_BYTES,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    })
    : undefined;
  const gpuReadSlots = gpuTimestamps
    ? Array.from({ length: 3 }, (_, index) => ({
      buffer: device.createBuffer({
        label: `timestamp read ${index}`,
        size: GPU_STAMP_BYTES,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }),
      pending: false,
    }))
    : [];
  const gpuStageAccum = new Float64Array(GPU_STAGE_NAMES.length);
  let gpuStageSamples = 0;
  profileLabel.textContent = gpuTimestamps ? "gpu …" : "gpu timestamps unavailable";

  const passTimestamp = (
    index: number,
    where: "begin" | "end",
  ): GPUComputePassTimestampWrites | undefined => {
    if (!gpuQuerySet) return undefined;
    return where === "begin"
      ? { querySet: gpuQuerySet, beginningOfPassWriteIndex: index }
      : { querySet: gpuQuerySet, endOfPassWriteIndex: index };
  };

  const brickCountReadBuffer = device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  let brickStatsPending = false;
  let lastBrickSampleAt = 0;

  let last = performance.now();
  let sampleMs = 0;
  let sampleFrames = 0;

  const frame = () => {
    let shouldSampleBricks = false;
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(canvas.clientWidth * scale));
    const height = Math.max(1, Math.floor(canvas.clientHeight * scale));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    const nowStart = performance.now();
    const wallDt = Math.min(0.05, (nowStart - last) / 1000);
    writeInjectColor(wallDt);
    writeCamera();
    updateCursorAndBurstUniforms();

    const injecting = emitterValue[11] > 0.5;
    const bursting = emitterValue[19] > 0 || emitterValue[20] > 0;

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

    const encoder = device.createCommandEncoder();

    // 1. GPU-driven brick evaluation, grace-period recycling, neighbor dilation, and emitter seeding.
    encoder.copyBufferToBuffer(sparse.indirectArgsBuffer, 0, sparse.prevIndirectArgsBuffer, 0, 12);
    encoder.clearBuffer(sparse.indirectArgsBuffer, 0, 4);

    dispatchIndirect(encoder, evaluateAndRecycle, sparse.prevIndirectArgsBuffer, [
      { binding: 0, resource: pageTableView },
      { binding: 1, resource: { buffer: sparse.freeBricksBuffer } },
      { binding: 2, resource: { buffer: sparse.activeBricksBuffer } },
      { binding: 3, resource: { buffer: sparse.activeBricksScratchBuffer } },
      { binding: 4, resource: { buffer: sparse.brickCoordBuffer } },
      { binding: 5, resource: { buffer: sparse.pageClaimBuffer } },
      { binding: 6, resource: { buffer: sparse.dilateMasksBuffer } },
      { binding: 7, resource: { buffer: sparse.indirectArgsBuffer } },
      { binding: 8, resource: sparse.scalarsPool.read.createView() },
      { binding: 9, resource: sparse.velocityPool.read.createView() },
    ], passTimestamp(0, "begin"));

    dispatchFixed(encoder, beginAllocate, 1, 1, 1, [
      { binding: 1, resource: { buffer: sparse.freeBricksBuffer } },
      { binding: 7, resource: { buffer: sparse.indirectArgsBuffer } },
      { binding: 10, resource: { buffer: sparse.survivorIndirectArgsBuffer } },
      { binding: 11, resource: { buffer: sparse.newBricksBuffer } },
    ]);

    dispatchIndirect(encoder, dilateBricks, sparse.survivorIndirectArgsBuffer, [
      { binding: 0, resource: pageTableView },
      { binding: 1, resource: { buffer: sparse.freeBricksBuffer } },
      { binding: 3, resource: { buffer: sparse.activeBricksScratchBuffer } },
      { binding: 4, resource: { buffer: sparse.brickCoordBuffer } },
      { binding: 5, resource: { buffer: sparse.pageClaimBuffer } },
      { binding: 6, resource: { buffer: sparse.dilateMasksBuffer } },
      { binding: 7, resource: { buffer: sparse.indirectArgsBuffer } },
      { binding: 11, resource: { buffer: sparse.newBricksBuffer } },
    ]);

    if (injecting || bursting) {
      const groups = PAGE_RESOLUTION / 4;
      dispatchFixed(encoder, seedEmitterBricks, groups, groups, groups, [
        { binding: 0, resource: pageTableView },
        { binding: 1, resource: { buffer: sparse.freeBricksBuffer } },
        { binding: 3, resource: { buffer: sparse.activeBricksScratchBuffer } },
        { binding: 4, resource: { buffer: sparse.brickCoordBuffer } },
        { binding: 5, resource: { buffer: sparse.pageClaimBuffer } },
        { binding: 7, resource: { buffer: sparse.indirectArgsBuffer } },
        { binding: 11, resource: { buffer: sparse.newBricksBuffer } },
        { binding: 12, resource: { buffer: emitterBuffer } },
      ]);
    }

    dispatchFixed(encoder, finishAllocate, 1, 1, 1, [
      { binding: 1, resource: { buffer: sparse.freeBricksBuffer } },
    ]);

    encoder.copyBufferToBuffer(
      sparse.activeBricksScratchBuffer,
      0,
      sparse.activeBricksBuffer,
      0,
      4 * BRICK_CAPACITY,
    );
    encoder.copyBufferToBuffer(
      sparse.newBricksBuffer,
      0,
      sparse.newBrickIndirectArgsBuffer,
      0,
      12,
    );

    const poolsToClear = [
      sparse.scalarsPool.read,
      sparse.scalarsPool.write,
      sparse.velocityPool.read,
      sparse.velocityPool.write,
      sparse.pressurePool.read,
      sparse.pressurePool.write,
      sparse.scratchPool,
    ];
    for (const pool of poolsToClear) {
      dispatchIndirect(encoder, clearNewBricks, sparse.newBrickIndirectArgsBuffer, [
        { binding: 13, resource: pool.createView() },
        { binding: 14, resource: { buffer: sparse.newBricksBuffer } },
      ]);
    }

    // Populate newly allocated bricks' aprons from occupied neighbors before advection.
    dispatchUpdateAprons(encoder, sparse.scalarsPool.read, "scalar");
    dispatchUpdateAprons(encoder, sparse.velocityPool.read, "velocity");
    dispatchUpdateAprons(encoder, sparse.pressurePool.read, "pressure", passTimestamp(1, "end"));

    // 2. Indirect MacCormack scalar advection + semi-Lagrangian velocity advection.
    dispatchIndirect(encoder, advectScalar, sparse.indirectArgsBuffer, [
      { binding: 0, resource: pageTableView },
      { binding: 1, resource: { buffer: sparse.activeBricksBuffer } },
      { binding: 2, resource: { buffer: sparse.brickCoordBuffer } },
      { binding: 3, resource: linearSampler },
      { binding: 4, resource: sparse.scalarsPool.read.createView() },
      { binding: 5, resource: sparse.velocityPool.read.createView() },
      { binding: 6, resource: sparse.scratchPool.createView() },
    ]);
    dispatchUpdateAprons(encoder, sparse.scratchPool, "scalar");

    dispatchIndirect(encoder, maccormack, sparse.indirectArgsBuffer, [
      { binding: 0, resource: pageTableView },
      { binding: 1, resource: { buffer: sparse.activeBricksBuffer } },
      { binding: 2, resource: { buffer: sparse.brickCoordBuffer } },
      { binding: 3, resource: linearSampler },
      { binding: 4, resource: sparse.scalarsPool.read.createView() },
      { binding: 5, resource: sparse.velocityPool.read.createView() },
      { binding: 8, resource: sparse.scratchPool.createView() },
      { binding: 9, resource: sparse.scalarsPool.write.createView() },
    ]);
    swapPool(sparse.scalarsPool);
    dispatchUpdateAprons(encoder, sparse.scalarsPool.read, "scalar");

    dispatchIndirect(encoder, advectVelocity, sparse.indirectArgsBuffer, [
      { binding: 0, resource: pageTableView },
      { binding: 1, resource: { buffer: sparse.activeBricksBuffer } },
      { binding: 2, resource: { buffer: sparse.brickCoordBuffer } },
      { binding: 3, resource: linearSampler },
      { binding: 5, resource: sparse.velocityPool.read.createView() },
      { binding: 7, resource: sparse.velocityPool.write.createView() },
    ]);
    swapPool(sparse.velocityPool);
    dispatchUpdateAprons(encoder, sparse.velocityPool.read, "velocity", passTimestamp(2, "end"));

    // 3. Indirect Forces: 3D vorticity confinement, curl turbulence, and buoyancy.
    if (confinement > 0 || curl > 0 || buoyancy !== 0) {
      dispatchIndirect(encoder, vorticity, sparse.indirectArgsBuffer, [
        { binding: 0, resource: { buffer: sparse.activeBricksBuffer } },
        { binding: 2, resource: sparse.velocityPool.read.createView() },
        { binding: 3, resource: sparse.scratchPool.createView() },
      ]);
      dispatchUpdateAprons(encoder, sparse.scratchPool, "scalar");

      dispatchIndirect(encoder, confine, sparse.indirectArgsBuffer, [
        { binding: 0, resource: { buffer: sparse.activeBricksBuffer } },
        { binding: 1, resource: { buffer: sparse.brickCoordBuffer } },
        { binding: 2, resource: sparse.velocityPool.read.createView() },
        { binding: 4, resource: sparse.scratchPool.createView() },
        { binding: 5, resource: sparse.scalarsPool.read.createView() },
        { binding: 6, resource: sparse.velocityPool.write.createView() },
        { binding: 7, resource: { buffer: turbulenceBuffer } },
      ]);
      swapPool(sparse.velocityPool);
      dispatchUpdateAprons(encoder, sparse.velocityPool.read, "velocity");
    }

    // 4. Indirect Emitter & Burst injection + CFD open-outflow/floor velocity boundary.
    if (injecting || bursting) {
      dispatchIndirect(encoder, emitScalar, sparse.indirectArgsBuffer, [
        { binding: 0, resource: { buffer: sparse.activeBricksBuffer } },
        { binding: 1, resource: { buffer: sparse.brickCoordBuffer } },
        { binding: 2, resource: { buffer: emitterBuffer } },
        { binding: 3, resource: sparse.scalarsPool.read.createView() },
        { binding: 4, resource: sparse.scalarsPool.write.createView() },
      ]);
      swapPool(sparse.scalarsPool);
      dispatchUpdateAprons(encoder, sparse.scalarsPool.read, "scalar");
    }

    if (injecting) {
      dispatchIndirect(encoder, emitVelocity, sparse.indirectArgsBuffer, [
        { binding: 0, resource: { buffer: sparse.activeBricksBuffer } },
        { binding: 1, resource: { buffer: sparse.brickCoordBuffer } },
        { binding: 2, resource: { buffer: emitterBuffer } },
        { binding: 5, resource: sparse.velocityPool.read.createView() },
        { binding: 6, resource: sparse.velocityPool.write.createView() },
      ]);
      swapPool(sparse.velocityPool);
    }

    dispatchIndirect(encoder, boundary, sparse.indirectArgsBuffer, [
      { binding: 0, resource: { buffer: sparse.activeBricksBuffer } },
      { binding: 1, resource: { buffer: sparse.brickCoordBuffer } },
      { binding: 2, resource: sparse.velocityPool.read.createView() },
      { binding: 3, resource: sparse.velocityPool.write.createView() },
    ]);
    swapPool(sparse.velocityPool);
    dispatchUpdateAprons(encoder, sparse.velocityPool.read, "velocity", passTimestamp(3, "end"));

    // 5. Indirect Divergence (with burst div -= expansionRate), Jacobi Pressure, and Gradient Subtract.
    dispatchIndirect(encoder, divergence, sparse.indirectArgsBuffer, [
      { binding: 0, resource: { buffer: sparse.activeBricksBuffer } },
      { binding: 1, resource: { buffer: sparse.brickCoordBuffer } },
      { binding: 2, resource: sparse.velocityPool.read.createView() },
      { binding: 3, resource: { buffer: emitterBuffer } },
      { binding: 4, resource: sparse.scratchPool.createView() },
    ]);

    for (let step = 0; step < PRESSURE_STEPS; step++) {
      dispatchIndirect(encoder, jacobi, sparse.indirectArgsBuffer, [
        { binding: 0, resource: { buffer: sparse.activeBricksBuffer } },
        { binding: 1, resource: sparse.pressurePool.read.createView() },
        { binding: 2, resource: sparse.scratchPool.createView() },
        { binding: 3, resource: sparse.pressurePool.write.createView() },
      ]);
      swapPool(sparse.pressurePool);
      dispatchUpdateAprons(encoder, sparse.pressurePool.read, "pressure");
    }

    dispatchIndirect(encoder, subtract, sparse.indirectArgsBuffer, [
      { binding: 0, resource: { buffer: sparse.activeBricksBuffer } },
      { binding: 1, resource: { buffer: sparse.brickCoordBuffer } },
      { binding: 2, resource: sparse.velocityPool.read.createView() },
      { binding: 3, resource: sparse.pressurePool.read.createView() },
      { binding: 4, resource: sparse.velocityPool.write.createView() },
    ]);
    swapPool(sparse.velocityPool);

    dispatchIndirect(encoder, boundary, sparse.indirectArgsBuffer, [
      { binding: 0, resource: { buffer: sparse.activeBricksBuffer } },
      { binding: 1, resource: { buffer: sparse.brickCoordBuffer } },
      { binding: 2, resource: sparse.velocityPool.read.createView() },
      { binding: 3, resource: sparse.velocityPool.write.createView() },
    ]);
    swapPool(sparse.velocityPool);
    dispatchUpdateAprons(encoder, sparse.velocityPool.read, "velocity", passTimestamp(4, "end"));

    // 6. Sparse Light Volume Cache + Page-Table Volumetric Raymarcher.
    debugValue[0] = wireInput.checked ? 1 : 0;
    debugValue[1] = smokeInput.checked ? 1 : 0;
    debugValue[2] = mode;
    device.queue.writeBuffer(debugBuffer, 0, debugValue);

    if (smokeInput.checked && mode === 1) {
      dispatchIndirect(encoder, bakeLight, sparse.indirectArgsBuffer, [
        { binding: 1, resource: sparse.scalarsPool.read.createView() },
        { binding: 2, resource: linearSampler },
        { binding: 4, resource: pageTableView },
        { binding: 8, resource: { buffer: sparse.activeBricksBuffer } },
        { binding: 9, resource: { buffer: sparse.brickCoordBuffer } },
        { binding: 10, resource: sparse.scratchPool.createView() },
      ]);
      dispatchUpdateAprons(encoder, sparse.scratchPool, "scalar");
    }
    if (smokeInput.checked && mode === 3) {
      dispatchUpdateAprons(encoder, sparse.pressurePool.read, "scalar");
    }

    dispatchFixed(
      encoder,
      present,
      Math.ceil(width / 8),
      Math.ceil(height / 8),
      1,
      [
        { binding: 0, resource: context.getCurrentTexture().createView() },
        { binding: 1, resource: sparse.scalarsPool.read.createView() },
        { binding: 2, resource: linearSampler },
        { binding: 3, resource: { buffer: cameraBuffer } },
        { binding: 4, resource: pageTableView },
        { binding: 5, resource: { buffer: debugBuffer } },
        { binding: 6, resource: sparse.velocityPool.read.createView() },
        { binding: 7, resource: sparse.pressurePool.read.createView() },
        { binding: 11, resource: sparse.scratchPool.createView() },
      ],
      passTimestamp(5, "end"),
    );

    if (!brickStatsPending && nowStart - lastBrickSampleAt >= 200) {
      encoder.copyBufferToBuffer(sparse.indirectArgsBuffer, 0, brickCountReadBuffer, 0, 4);
      shouldSampleBricks = true;
    }

    const timestampSlot = gpuQuerySet && gpuResolveBuffer
      ? gpuReadSlots.find((slot) => !slot.pending)
      : undefined;
    if (gpuQuerySet && gpuResolveBuffer) {
      encoder.resolveQuerySet(gpuQuerySet, 0, GPU_STAMP_COUNT, gpuResolveBuffer, 0);
      if (timestampSlot) {
        encoder.copyBufferToBuffer(gpuResolveBuffer, 0, timestampSlot.buffer, 0, GPU_STAMP_BYTES);
        timestampSlot.pending = true;
      }
    }

    device.queue.submit([encoder.finish()]);

    if (timestampSlot) {
      const slot = timestampSlot;
      void slot.buffer.mapAsync(GPUMapMode.READ).then(() => {
        const stamps: bigint[] = [];
        try {
          const view = new BigUint64Array(slot.buffer.getMappedRange());
          for (let i = 0; i < GPU_STAMP_COUNT; i++) stamps.push(view[i]);
        } finally {
          slot.buffer.unmap();
          slot.pending = false;
        }
        const deltas: number[] = [];
        for (let i = 0; i < GPU_STAGE_NAMES.length; i++) {
          const delta = stamps[i + 1] - stamps[i];
          if (delta < 0n) return;
          deltas.push(Number(delta) / 1e6);
        }
        for (let i = 0; i < deltas.length; i++) gpuStageAccum[i] += deltas[i];
        gpuStageSamples += 1;
      }).catch(() => {
        slot.pending = false;
      });
    }

    if (shouldSampleBricks) {
      brickStatsPending = true;
      lastBrickSampleAt = nowStart;
      void brickCountReadBuffer
        .mapAsync(GPUMapMode.READ)
        .then(() => {
          const active = new Uint32Array(brickCountReadBuffer.getMappedRange())[0];
          brickCountReadBuffer.unmap();
          const pct = ((active / BRICK_CAPACITY) * 100).toFixed(1);
          brickCountLabel.textContent = `bricks: ${active} / ${BRICK_CAPACITY} (${pct}%)`;
          brickStatsPending = false;
        })
        .catch(() => {
          brickStatsPending = false;
        });
    }

    const nowEnd = performance.now();
    sampleMs += nowEnd - last;
    sampleFrames += 1;
    last = nowEnd;
    if (sampleMs >= 200) {
      const ms = sampleMs / sampleFrames;
      stats.textContent = `${(1000 / ms).toFixed(0)} fps\n${ms.toFixed(2)} ms`;
      sampleMs = 0;
      sampleFrames = 0;
      if (gpuTimestamps && gpuStageSamples > 0) {
        const averages = GPU_STAGE_NAMES.map((_, index) => gpuStageAccum[index] / gpuStageSamples);
        const total = averages.reduce((sum, stageMs) => sum + stageMs, 0);
        const lines = [`${"gpu".padEnd(10)}${total.toFixed(2)} ms`];
        GPU_STAGE_NAMES.forEach((name, index) => {
          lines.push(`${name.padEnd(10)}${averages[index].toFixed(2)}`);
        });
        profileLabel.textContent = lines.join("\n");
        gpuStageAccum.fill(0);
        gpuStageSamples = 0;
      }
    }

    requestAnimationFrame(frame);
  };

  requestAnimationFrame(frame);
} catch (error) {
  document.body.textContent = error instanceof Error ? error.message : String(error);
}
