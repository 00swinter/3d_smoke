const DT = 0.5;
// Per frame, so a fast blast slows into a rolling cloud.
const VELOCITY_DRAG = 0.985;

struct SparseInfo {
  enabled: u32,
}

@group(1) @binding(0) var<storage, read> brick_origins: array<u32>;
@group(1) @binding(1) var<uniform> sparse_info: SparseInfo;

// Dense dispatches pass global ids through. Indirect dispatches cover each
// 8x8x8 brick with two 8x8x4 workgroups (workgroup_id.y selects the z half).
fn sparse_id(global_id: vec3<u32>, local_id: vec3<u32>, workgroup_id: vec3<u32>) -> vec3<u32> {
  if (sparse_info.enabled == 0u || workgroup_id.x >= arrayLength(&brick_origins)) {
    return global_id;
  }
  let packed = brick_origins[workgroup_id.x];
  let origin = vec3<u32>(packed & 0x3FFu, (packed >> 10u) & 0x3FFu, (packed >> 20u) & 0x3FFu);
  return origin + vec3<u32>(local_id.x, local_id.y, local_id.z + workgroup_id.y * 4u);
}

// Hardware trilinear. `pos` is a texel coordinate; texel i is centered at uvw (i+0.5)/size.
fn sample_tex(tex: texture_3d<f32>, samp: sampler, pos: vec3<f32>) -> vec4<f32> {
  let size = vec3<f32>(textureDimensions(tex));
  let p = clamp(pos, vec3<f32>(0.0), size - 1.0);
  return textureSampleLevel(tex, samp, (p + 0.5) / size, 0.0);
}

struct Bounds4 {
  lo: vec4<f32>,
  hi: vec4<f32>,
}

// Range of the texels trilinear filtering actually blends at pos, per channel.
// Stays on textureLoad so the MacCormack clamp is the exact neighbor set.
fn sample_bounds4(tex: texture_3d<f32>, pos: vec3<f32>) -> Bounds4 {
  let max_i = vec3<i32>(textureDimensions(tex)) - 1;
  let p = clamp(pos, vec3<f32>(0.0), vec3<f32>(max_i));
  let i0 = vec3<i32>(floor(p));
  let i1 = select(i0, min(i0 + 1, max_i), fract(p) > vec3<f32>(0.0));

  let c000 = textureLoad(tex, i0, 0);
  let c100 = textureLoad(tex, vec3(i1.x, i0.y, i0.z), 0);
  let c010 = textureLoad(tex, vec3(i0.x, i1.y, i0.z), 0);
  let c110 = textureLoad(tex, vec3(i1.x, i1.y, i0.z), 0);
  let c001 = textureLoad(tex, vec3(i0.x, i0.y, i1.z), 0);
  let c101 = textureLoad(tex, vec3(i1.x, i0.y, i1.z), 0);
  let c011 = textureLoad(tex, vec3(i0.x, i1.y, i1.z), 0);
  let c111 = textureLoad(tex, i1, 0);

  return Bounds4(
    min(min(min(c000, c100), min(c010, c110)), min(min(c001, c101), min(c011, c111))),
    max(max(max(c000, c100), max(c010, c110)), max(max(c001, c101), max(c011, c111))),
  );
}

// MacCormack on density and premultiplied color. Overshoot on a channel falls back to that channel's semi-Lagrangian value.
fn correct_scalars(src: texture_3d<f32>, hat: texture_3d<f32>, samp: sampler, pos: vec3<f32>, vel: vec3<f32>) -> vec4<f32> {
  let coord = vec3<i32>(pos);
  let predicted = textureLoad(hat, coord, 0);
  let backward = sample_tex(hat, samp, pos + DT * vel);
  let corrected = predicted + 0.5 * (textureLoad(src, coord, 0) - backward);
  let bounds = sample_bounds4(src, pos - DT * vel);
  let overshoot = (corrected < bounds.lo) | (corrected > bounds.hi);
  return select(corrected, predicted, overshoot);
}

// Backtrace outside the open faces is clean air. The floor (uvw.y < 0) is solid, so it stays clamped.
fn departure_outside(pos: vec3<f32>, size: vec3<f32>) -> bool {
  let uvw = (pos + 0.5) / size;
  return uvw.x < 0.0 || uvw.x > 1.0 || uvw.z < 0.0 || uvw.z > 1.0 || uvw.y > 1.0;
}

// Velocity is stored in coarse voxels. Scale it into the scalar grid, sampling in normalized UVW so the hardware filter upsamples it.
fn velocity_at_scalar(velocity_tex: texture_3d<f32>, velocity_sampler: sampler, scalar_size: vec3<f32>, pos: vec3<f32>) -> vec3<f32> {
  let uvw = (pos + 0.5) / scalar_size;
  let vel = textureSampleLevel(velocity_tex, velocity_sampler, uvw, 0.0).xyz;
  let vel_size = vec3<f32>(textureDimensions(velocity_tex));
  return vel * (scalar_size / vel_size);
}

@group(0) @binding(0) var scalar_read: texture_3d<f32>;
@group(0) @binding(1) var scalar_velocity: texture_3d<f32>;
@group(0) @binding(2) var scalar_sampler: sampler;
@group(0) @binding(3) var scalar_hat: texture_storage_3d<rgba16float, write>;

// Predictor for the scalar grid. hat(pos) = scalars(pos - dt * vel).
@compute @workgroup_size(8, 8, 4)
fn advect_scalar(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
  let id = sparse_id(global_id, local_id, workgroup_id);
  let size = textureDimensions(scalar_read);
  if (any(id >= size)) {
    return;
  }

  let pos = vec3<f32>(id);
  let size_f = vec3<f32>(size);
  let vel = velocity_at_scalar(scalar_velocity, scalar_sampler, size_f, pos);
  let src = pos - DT * vel;
  var advected = vec4<f32>(0.0);
  if (!departure_outside(src, size_f)) {
    advected = sample_tex(scalar_read, scalar_sampler, src);
  }
  textureStore(scalar_hat, vec3<i32>(id), advected);
}

@group(0) @binding(4) var velocity_read: texture_3d<f32>;
@group(0) @binding(5) var velocity_write: texture_storage_3d<rgba16float, write>;
@group(0) @binding(11) var velocity_sampler: sampler;

// Predictor for the velocity grid. Velocity stays semi-Lagrangian, in its own voxels.
@compute @workgroup_size(8, 8, 4)
fn advect_velocity(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
  let id = sparse_id(global_id, local_id, workgroup_id);
  let size = textureDimensions(velocity_read);
  if (any(id >= size)) {
    return;
  }

  let pos = vec3<f32>(id);
  let vel = sample_tex(velocity_read, velocity_sampler, pos).xyz;
  let src = pos - DT * vel;
  let advected = sample_tex(velocity_read, velocity_sampler, src).xyz * VELOCITY_DRAG;
  textureStore(velocity_write, vec3<i32>(id), vec4(advected, 0.0));
}

// Bindings start at 6 so this entry point can share the module with the predictors.
@group(0) @binding(6) var mac_scalar_read: texture_3d<f32>;
@group(0) @binding(7) var mac_velocity: texture_3d<f32>;
@group(0) @binding(8) var mac_sampler: sampler;
@group(0) @binding(9) var mac_scalar_hat: texture_3d<f32>;
@group(0) @binding(10) var mac_scalar_write: texture_storage_3d<rgba16float, write>;



// Corrector. Scalars use MacCormack. Velocity was already written by advect_velocity.

// Exponential decay rate for a thick plume (smoothstep fully on by density 0.45).
const DISSIPATION_CORE = 0.001;
// Exponential decay rate for a faint wisp (smoothstep fully off below density 0.12).
const DISSIPATION_MIST = 0.1;
// Decay multiplier where density fell since last frame. Eases to 1 inside a thick plume.
const FALLING_BOOST = 1.75;
// Linear density removed per time unit from faint smoke, so leftover haze hits exact 0.
const EROSION_RATE = 0.025;

@compute @workgroup_size(8, 8, 4)
fn maccormack(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
  let id = sparse_id(global_id, local_id, workgroup_id);
  let size = textureDimensions(mac_scalar_read);
  if (any(id >= size)) {
    return;
  }

  let pos = vec3<f32>(id);
  let size_f = vec3<f32>(size);
  let vel = velocity_at_scalar(mac_velocity, mac_sampler, size_f, pos);
  let coord = vec3<i32>(id);
  if (departure_outside(pos - DT * vel, size_f)) {
    textureStore(mac_scalar_write, coord, vec4<f32>(0.0));
    return;
  }

  var advected = correct_scalars(mac_scalar_read, mac_scalar_hat, mac_sampler, pos, vel);
  let density = advected.r;
  // Exact zero lets an empty 8³ brick drop out of the sparse dispatch.
  if (density <= 1e-5) {
    textureStore(mac_scalar_write, coord, vec4<f32>(0.0));
    return;
  }

  let plume_mask = smoothstep(0.12, 0.45, density);
  var rate = mix(DISSIPATION_MIST, DISSIPATION_CORE, plume_mask);
  let prev_density = textureLoad(mac_scalar_read, coord, 0).r;
  if (density < prev_density) {
    rate *= mix(FALLING_BOOST, 1.0, plume_mask);
  }

  var new_density = density * exp(-rate * DT);
  new_density = max(0.0, new_density - EROSION_RATE * (1.0 - plume_mask) * DT);
  // Scale premultiplied gba with density so the hue stays put as the smoke thins.
  advected *= new_density / density;
  textureStore(mac_scalar_write, coord, advected);
}
