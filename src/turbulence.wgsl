// Appended to sparse.wgsl. Indirect 3D vorticity confinement, divergence-free curl turbulence, and buoyancy.

struct Turbulence {
  confinement: f32,
  noise: f32,
  time: f32,
  dt: f32,
  buoyancy: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
}

const MAX_FORCE_SPEED: f32 = 14.0;

fn hash13(p: vec3<f32>) -> f32 {
  var p3 = fract(p * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

fn noise_grad(p: vec3<f32>) -> vec3<f32> {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let du = 6.0 * f * (1.0 - f);

  let c000 = hash13(i);
  let c100 = hash13(i + vec3<f32>(1.0, 0.0, 0.0));
  let c010 = hash13(i + vec3<f32>(0.0, 1.0, 0.0));
  let c110 = hash13(i + vec3<f32>(1.0, 1.0, 0.0));
  let c001 = hash13(i + vec3<f32>(0.0, 0.0, 1.0));
  let c101 = hash13(i + vec3<f32>(1.0, 0.0, 1.0));
  let c011 = hash13(i + vec3<f32>(0.0, 1.0, 1.0));
  let c111 = hash13(i + vec3<f32>(1.0, 1.0, 1.0));

  let x00 = mix(c000, c100, u.x);
  let x10 = mix(c010, c110, u.x);
  let x01 = mix(c001, c101, u.x);
  let x11 = mix(c011, c111, u.x);
  let y0 = mix(x00, x10, u.y);
  let y1 = mix(x01, x11, u.y);

  return vec3<f32>(
    mix(
      mix((c100 - c000) * du.x, (c110 - c010) * du.x, u.y),
      mix((c101 - c001) * du.x, (c111 - c011) * du.x, u.y),
      u.z,
    ),
    mix(x10 - x00, x11 - x01, u.z) * du.y,
    (y1 - y0) * du.z,
  );
}

fn curl_octave(p: vec3<f32>, wavelength: f32, seed: f32) -> vec3<f32> {
  let freq = 1.0 / wavelength;
  let q = p * freq + vec3<f32>(seed);
  let gx = noise_grad(q);
  let gy = noise_grad(q + vec3<f32>(19.1, 7.7, 3.3));
  let gz = noise_grad(q + vec3<f32>(3.7, 17.2, 11.9));
  return freq * vec3<f32>(gz.y - gy.z, gx.z - gz.x, gy.x - gx.y);
}

// Four octaves (24, 12, 6, 3 voxels) scaled for the 512³ virtual grid.
fn curl_noise(pos: vec3<f32>, time: f32) -> vec3<f32> {
  var v = vec3<f32>(0.0);
  var wavelength = 24.0;
  var amp = 1.0;
  for (var octave = 0; octave < 4; octave++) {
    let drift = vec3<f32>(0.9, 0.45, 0.7) + f32(octave) * vec3<f32>(0.35, 0.5, 0.28);
    v += amp * curl_octave(pos + time * drift, wavelength, f32(octave) * 23.0);
    wavelength *= 0.5;
    amp *= 0.5;
  }
  return v * 4.2;
}

@group(0) @binding(0) var<storage, read> active_bricks: ActiveBricks;
@group(0) @binding(1) var<storage, read> brick_coords: BrickCoords;
@group(0) @binding(2) var velocity_in: texture_3d<f32>;
@group(0) @binding(3) var vorticity_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var vorticity_in: texture_3d<f32>;
@group(0) @binding(5) var scalars_in: texture_3d<f32>;
@group(0) @binding(6) var velocity_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var<uniform> turbulence: Turbulence;

// ω = curl(v) using synchronized 10³ velocity slot. Stores (ω.xyz, |ω|).
@compute @workgroup_size(8, 8, 8)
fn vorticity(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_pos: vec3<u32>,
) {
  let brick_id = active_bricks.ids[workgroup_id.x];
  let texel = vec3<i32>(interior_texel(brick_id, local_pos));

  let left = textureLoad(velocity_in, texel - vec3<i32>(1, 0, 0), 0).xyz;
  let right = textureLoad(velocity_in, texel + vec3<i32>(1, 0, 0), 0).xyz;
  let down = textureLoad(velocity_in, texel - vec3<i32>(0, 1, 0), 0).xyz;
  let up = textureLoad(velocity_in, texel + vec3<i32>(0, 1, 0), 0).xyz;
  let back = textureLoad(velocity_in, texel - vec3<i32>(0, 0, 1), 0).xyz;
  let front = textureLoad(velocity_in, texel + vec3<i32>(0, 0, 1), 0).xyz;

  let w = 0.5 * vec3<f32>(
    (up.z - down.z) - (front.y - back.y),
    (front.x - back.x) - (right.z - left.z),
    (right.y - left.y) - (up.x - down.x),
  );
  textureStore(vorticity_out, texel, vec4<f32>(w, length(w)));
}

// N = grad(|ω|) / |grad(|ω|)|, force = confinement * (N × ω).
fn confine_force(texel: vec3<i32>) -> vec3<f32> {
  let center = textureLoad(vorticity_in, texel, 0);
  let omega = center.xyz;
  let left = textureLoad(vorticity_in, texel - vec3<i32>(1, 0, 0), 0).w;
  let right = textureLoad(vorticity_in, texel + vec3<i32>(1, 0, 0), 0).w;
  let down = textureLoad(vorticity_in, texel - vec3<i32>(0, 1, 0), 0).w;
  let up = textureLoad(vorticity_in, texel + vec3<i32>(0, 1, 0), 0).w;
  let back = textureLoad(vorticity_in, texel - vec3<i32>(0, 0, 1), 0).w;
  let front = textureLoad(vorticity_in, texel + vec3<i32>(0, 0, 1), 0).w;

  let eta = vec3<f32>(right - left, up - down, front - back);
  let eta_len = length(eta);
  if (eta_len < 1e-4) {
    return vec3<f32>(0.0);
  }
  return cross(eta / eta_len, omega);
}

@compute @workgroup_size(8, 8, 8)
fn confine(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_pos: vec3<u32>,
) {
  let brick_id = active_bricks.ids[workgroup_id.x];
  let page = brick_coords.coord[brick_id].xyz;
  let global_voxel = page * 8u + local_pos;
  let texel = vec3<i32>(interior_texel(brick_id, local_pos));

  var vel = textureLoad(velocity_in, texel, 0).xyz;
  let density = textureLoad(scalars_in, texel, 0).r;
  let mask = smoothstep(0.02, 0.18, density);

  var force = vec3<f32>(0.0, 0.36 * turbulence.buoyancy * density, 0.0);

  if (turbulence.noise > 0.0) {
    var kick = turbulence.noise * curl_noise(vec3<f32>(global_voxel), turbulence.time);
    let kick_len = length(kick);
    if (kick_len > 2.5) {
      kick *= 2.5 / kick_len;
    }
    force += kick;
  }

  if (turbulence.confinement > 0.0) {
    var spin = turbulence.confinement * confine_force(texel);
    let spin_len = length(spin);
    if (spin_len > 5.0) {
      spin *= 5.0 / spin_len;
    }
    force += spin;
  }

  vel += turbulence.dt * mask * force;
  let speed = length(vel);
  if (speed > MAX_FORCE_SPEED) {
    vel *= MAX_FORCE_SPEED / speed;
  }
  textureStore(velocity_out, texel, vec4<f32>(vel, 0.0));
}
