const DT = 0.5;
// Per frame, so a fast blast slows into a rolling cloud.
const VELOCITY_DRAG = 0.985;

fn sample_tex(tex: texture_3d<f32>, pos: vec3<f32>) -> vec4<f32> {
  let max_i = vec3<i32>(textureDimensions(tex)) - 1;
  let p = clamp(pos, vec3<f32>(0.0), vec3<f32>(max_i));
  let i0 = vec3<i32>(floor(p));
  let f = fract(p);
  let i1 = min(i0 + 1, max_i);

  let c000 = textureLoad(tex, i0, 0);
  let c100 = textureLoad(tex, vec3(i1.x, i0.y, i0.z), 0);
  let c010 = textureLoad(tex, vec3(i0.x, i1.y, i0.z), 0);
  let c110 = textureLoad(tex, vec3(i1.x, i1.y, i0.z), 0);
  let c001 = textureLoad(tex, vec3(i0.x, i0.y, i1.z), 0);
  let c101 = textureLoad(tex, vec3(i1.x, i0.y, i1.z), 0);
  let c011 = textureLoad(tex, vec3(i0.x, i1.y, i1.z), 0);
  let c111 = textureLoad(tex, i1, 0);

  let y0 = mix(mix(c000, c100, f.x), mix(c010, c110, f.x), f.y);
  let y1 = mix(mix(c001, c101, f.x), mix(c011, c111, f.x), f.y);
  return mix(y0, y1, f.z);
}

struct Bounds4 {
  lo: vec4<f32>,
  hi: vec4<f32>,
}

// Range of the texels trilinear filtering actually blends at pos, per channel.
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
fn correct_scalars(src: texture_3d<f32>, hat: texture_3d<f32>, pos: vec3<f32>, vel: vec3<f32>) -> vec4<f32> {
  let coord = vec3<i32>(pos);
  let predicted = textureLoad(hat, coord, 0);
  let backward = sample_tex(hat, pos + DT * vel);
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
@group(0) @binding(3) var scalar_hat: texture_storage_3d<rgba32float, write>;

// Predictor for the scalar grid. hat(pos) = scalars(pos - dt * vel).
@compute @workgroup_size(4, 4, 4)
fn advect_scalar(@builtin(global_invocation_id) id: vec3<u32>) {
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
    advected = sample_tex(scalar_read, src);
  }
  textureStore(scalar_hat, vec3<i32>(id), advected);
}

@group(0) @binding(4) var velocity_read: texture_3d<f32>;
@group(0) @binding(5) var velocity_write: texture_storage_3d<rgba32float, write>;

// Predictor for the velocity grid. Velocity stays semi-Lagrangian, in its own voxels.
@compute @workgroup_size(4, 4, 4)
fn advect_velocity(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = textureDimensions(velocity_read);
  if (any(id >= size)) {
    return;
  }

  let pos = vec3<f32>(id);
  let vel = sample_tex(velocity_read, pos).xyz;
  let src = pos - DT * vel;
  let advected = sample_tex(velocity_read, src).xyz * VELOCITY_DRAG;
  textureStore(velocity_write, vec3<i32>(id), vec4(advected, 0.0));
}

// Bindings start at 6 so this entry point can share the module with the predictors.
@group(0) @binding(6) var mac_scalar_read: texture_3d<f32>;
@group(0) @binding(7) var mac_velocity: texture_3d<f32>;
@group(0) @binding(8) var mac_sampler: sampler;
@group(0) @binding(9) var mac_scalar_hat: texture_3d<f32>;
@group(0) @binding(10) var mac_scalar_write: texture_storage_3d<rgba32float, write>;

// Corrector. Scalars use MacCormack. Velocity was already written by advect_velocity.
const DISSIPATION = 0.0095; // Increase to fade smoke faster (e.g. 0.005 = slow, 0.03 = fast)

@compute @workgroup_size(4, 4, 4)
fn maccormack(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = textureDimensions(mac_scalar_read);
  if (any(id >= size)) {
    return;
  }

  let pos = vec3<f32>(id);
  let size_f = vec3<f32>(size);
  let vel = velocity_at_scalar(mac_velocity, mac_sampler, size_f, pos);
  if (departure_outside(pos - DT * vel, size_f)) {
    textureStore(mac_scalar_write, vec3<i32>(id), vec4<f32>(0.0));
    return;
  }

  var advected = correct_scalars(mac_scalar_read, mac_scalar_hat, pos, vel);
  // Fade density and premultiplied color together so the hue stays put as the smoke thins.
  advected *= exp(-DISSIPATION * DT);
  textureStore(mac_scalar_write, vec3<i32>(id), advected);
}
