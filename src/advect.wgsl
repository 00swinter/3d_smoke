const DT = 0.5;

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

struct Bounds {
  lo: f32,
  hi: f32,
}

// Range of the texels trilinear filtering actually blends at pos.
fn sample_bounds(tex: texture_3d<f32>, pos: vec3<f32>) -> Bounds {
  let max_i = vec3<i32>(textureDimensions(tex)) - 1;
  let p = clamp(pos, vec3<f32>(0.0), vec3<f32>(max_i));
  let i0 = vec3<i32>(floor(p));
  let i1 = select(i0, min(i0 + 1, max_i), fract(p) > vec3<f32>(0.0));

  let c000 = textureLoad(tex, i0, 0).x;
  let c100 = textureLoad(tex, vec3(i1.x, i0.y, i0.z), 0).x;
  let c010 = textureLoad(tex, vec3(i0.x, i1.y, i0.z), 0).x;
  let c110 = textureLoad(tex, vec3(i1.x, i1.y, i0.z), 0).x;
  let c001 = textureLoad(tex, vec3(i0.x, i0.y, i1.z), 0).x;
  let c101 = textureLoad(tex, vec3(i1.x, i0.y, i1.z), 0).x;
  let c011 = textureLoad(tex, vec3(i0.x, i1.y, i1.z), 0).x;
  let c111 = textureLoad(tex, i1, 0).x;

  return Bounds(
    min(min(min(c000, c100), min(c010, c110)), min(min(c001, c101), min(c011, c111))),
    max(max(max(c000, c100), max(c010, c110)), max(max(c001, c101), max(c011, c111))),
  );
}

// MacCormack on one scalar. Overshoot falls back to the semi-Lagrangian value.
fn correct_scalar(src: texture_3d<f32>, hat: texture_3d<f32>, pos: vec3<f32>, vel: vec3<f32>) -> f32 {
  let coord = vec3<i32>(pos);
  let predicted = textureLoad(hat, coord, 0).x;
  let backward = sample_tex(hat, pos + DT * vel).x;
  let corrected = predicted + 0.5 * (textureLoad(src, coord, 0).x - backward);
  let bounds = sample_bounds(src, pos - DT * vel);
  let overshoot = corrected < bounds.lo || corrected > bounds.hi;
  return select(corrected, predicted, overshoot);
}

@group(0) @binding(0) var density_read: texture_3d<f32>;
@group(0) @binding(1) var velocity_read: texture_3d<f32>;
@group(0) @binding(2) var density_hat: texture_storage_3d<r32float, write>;
@group(0) @binding(3) var velocity_hat: texture_storage_3d<rgba32float, write>;

// Pass B predictor. hat(pos) = value(pos - dt * vel). Pressure is not advected.
@compute @workgroup_size(4, 4, 4)
fn advect(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = textureDimensions(density_read);
  if (any(id >= size)) {
    return;
  }

  let pos = vec3<f32>(id);
  let vel = sample_tex(velocity_read, pos).xyz;
  let src = pos - DT * vel;
  let coord = vec3<i32>(id);



  textureStore(density_hat, coord, vec4(sample_tex(density_read, src).x));
  textureStore(velocity_hat, coord, sample_tex(velocity_read, src));
}

// Bindings start at 4 so this entry point can share the module with the predictor.
@group(0) @binding(4) var mac_density_read: texture_3d<f32>;
@group(0) @binding(5) var mac_velocity_read: texture_3d<f32>;
@group(0) @binding(6) var mac_density_hat: texture_3d<f32>;
@group(0) @binding(7) var mac_velocity_hat: texture_3d<f32>;
@group(0) @binding(8) var density_write: texture_storage_3d<r32float, write>;
@group(0) @binding(9) var velocity_write: texture_storage_3d<rgba32float, write>;

// Pass B corrector. Density uses MacCormack. Velocity stays the semi-Lagrangian hat.
const DISSIPATION = 0.045; // Increase to fade smoke faster (e.g. 0.005 = slow, 0.03 = fast)

@compute @workgroup_size(4, 4, 4)
fn maccormack(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = textureDimensions(mac_density_read);
  if (any(id >= size)) {
    return;
  }

  // Clear outer 2-voxel border so smoke exits cleanly instead of pooling on the walls
  if (any(id <= vec3u(1u)) || any(id >= size - vec3u(2u))) {
    textureStore(density_write, vec3<i32>(id), vec4f(0.0));
    textureStore(velocity_write, vec3<i32>(id), textureLoad(mac_velocity_hat, vec3<i32>(id), 0));
    return;
  }

  let pos = vec3<f32>(id);
  let vel = sample_tex(mac_velocity_read, pos).xyz;
  let coord = vec3<i32>(id);

  // 1. Compute MacCormack advected density
  var density = correct_scalar(mac_density_read, mac_density_hat, pos, vel);

  // 2. Apply exponential dissipation (using your DT = 0.5 constant)
  density *= exp(-DISSIPATION * DT);

  textureStore(density_write, coord, vec4f(density));
  textureStore(velocity_write, coord, textureLoad(mac_velocity_hat, coord, 0));
}
