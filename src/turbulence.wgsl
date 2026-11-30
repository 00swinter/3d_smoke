struct SparseInfo {
  enabled: u32,
}

@group(1) @binding(0) var<storage, read> brick_origins: array<u32>;
@group(1) @binding(1) var<uniform> sparse_info: SparseInfo;

fn sparse_id(global_id: vec3<u32>, local_id: vec3<u32>, workgroup_id: vec3<u32>) -> vec3<u32> {
  if (sparse_info.enabled == 0u || workgroup_id.x >= arrayLength(&brick_origins)) {
    return global_id;
  }
  let packed = brick_origins[workgroup_id.x];
  let origin = vec3<u32>(packed & 0x3FFu, (packed >> 10u) & 0x3FFu, (packed >> 20u) & 0x3FFu);
  return origin + vec3<u32>(local_id.x, local_id.y, local_id.z + workgroup_id.y * 4u);
}

struct Turbulence {
  confinement: f32,
  noise: f32,
  time: f32,
  dt: f32,
  // Positive lifts smoke, negative drops it. Scaled by density, along +Y.
  buoyancy: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
}

fn hash13(p: vec3<f32>) -> f32 {
  var p3 = fract(p * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

// Derivative of trilinear value noise with respect to p. Lattice spacing is 1.
fn noise_grad(p: vec3<f32>) -> vec3<f32> {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let du = 6.0 * f * (1.0 - f);

  let c000 = hash13(i);
  let c100 = hash13(i + vec3(1.0, 0.0, 0.0));
  let c010 = hash13(i + vec3(0.0, 1.0, 0.0));
  let c110 = hash13(i + vec3(1.0, 1.0, 0.0));
  let c001 = hash13(i + vec3(0.0, 0.0, 1.0));
  let c101 = hash13(i + vec3(1.0, 0.0, 1.0));
  let c011 = hash13(i + vec3(0.0, 1.0, 1.0));
  let c111 = hash13(i + vec3(1.0, 1.0, 1.0));

  let x00 = mix(c000, c100, u.x);
  let x10 = mix(c010, c110, u.x);
  let x01 = mix(c001, c101, u.x);
  let x11 = mix(c011, c111, u.x);
  let y0 = mix(x00, x10, u.y);
  let y1 = mix(x01, x11, u.y);

  return vec3(
    mix(mix((c100 - c000) * du.x, (c110 - c010) * du.x, u.y), mix((c101 - c001) * du.x, (c111 - c011) * du.x, u.y), u.z),
    mix(x10 - x00, x11 - x01, u.z) * du.y,
    (y1 - y0) * du.z,
  );
}

// Curl of a 3-channel potential. wavelength is in voxels, so the eddies track the grid.
fn curl_octave(p: vec3<f32>, wavelength: f32, seed: f32) -> vec3<f32> {
  let freq = 1.0 / wavelength;
  let q = p * freq + vec3<f32>(seed);
  let gx = noise_grad(q);
  let gy = noise_grad(q + vec3(19.1, 7.7, 3.3));
  let gz = noise_grad(q + vec3(3.7, 17.2, 11.9));
  return freq * vec3(gz.y - gy.z, gx.z - gz.x, gy.x - gx.y);
}

// Three octaves, wavelengths 8, 4, and 2 voxels. Halving amplitude as frequency
// doubles keeps each octave at a similar velocity. The largest eddy stays
// inside the plume; a longer wave would shove the whole column sideways.
fn curl_noise(pos: vec3<f32>, time: f32) -> vec3<f32> {
  var v = vec3<f32>(0.0);
  var wavelength = 8.0;
  var amp = 1.0;
  for (var octave = 0; octave < 3; octave++) {
    let drift = vec3<f32>(0.45, 0.2, 0.32) + f32(octave) * vec3<f32>(0.18, 0.27, 0.14);
    v += amp * curl_octave(pos + time * drift, wavelength, f32(octave) * 23.0);
    wavelength *= 0.5;
    amp *= 0.5;
  }
  // Unscaled sum is a few tenths. Gain 1.6 makes a curl setting of 1 wrinkle
  // the cap; higher settings start to tear the column apart.
  return v * 1.6;
}

@group(0) @binding(0) var velocity_in: texture_3d<f32>;
@group(0) @binding(1) var vorticity_out: texture_storage_3d<rgba16float, write>;

fn velocity_at(coord: vec3<i32>, size: vec3<i32>) -> vec3<f32> {
  if (any(coord < vec3<i32>(0)) || any(coord >= size)) {
    return vec3<f32>(0.0);
  }
  return textureLoad(velocity_in, coord, 0).xyz;
}

// ω = curl(v). Central difference, solid walls outside the grid.
@compute @workgroup_size(8, 8, 4)
fn vorticity(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
  let id = sparse_id(global_id, local_id, workgroup_id);
  let size = vec3<i32>(textureDimensions(velocity_in));
  let c = vec3<i32>(id);
  if (any(c >= size)) {
    return;
  }

  let left = velocity_at(c - vec3(1, 0, 0), size);
  let right = velocity_at(c + vec3(1, 0, 0), size);
  let down = velocity_at(c - vec3(0, 1, 0), size);
  let up = velocity_at(c + vec3(0, 1, 0), size);
  let back = velocity_at(c - vec3(0, 0, 1), size);
  let front = velocity_at(c + vec3(0, 0, 1), size);
  let w = 0.5 * vec3(
    (up.z - down.z) - (front.y - back.y),
    (front.x - back.x) - (right.z - left.z),
    (right.y - left.y) - (up.x - down.x),
  );
  textureStore(vorticity_out, c, vec4(w, 0.0));
}

@group(0) @binding(0) var confine_velocity: texture_3d<f32>;
@group(0) @binding(1) var vorticity_in: texture_3d<f32>;
@group(0) @binding(2) var density_in: texture_3d<f32>;
@group(0) @binding(3) var velocity_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var<uniform> turbulence: Turbulence;
@group(0) @binding(5) var density_sampler: sampler;

fn vorticity_at(coord: vec3<i32>, size: vec3<i32>) -> vec3<f32> {
  if (any(coord < vec3<i32>(0)) || any(coord >= size)) {
    return vec3<f32>(0.0);
  }
  return textureLoad(vorticity_in, coord, 0).xyz;
}

// N = grad(|ω|) / |grad(|ω|)|, force = confinement * (N × ω). Fedkiw et al.
fn confine_force(c: vec3<i32>, size: vec3<i32>) -> vec3<f32> {
  let omega = textureLoad(vorticity_in, c, 0).xyz;
  let left = length(vorticity_at(c - vec3(1, 0, 0), size));
  let right = length(vorticity_at(c + vec3(1, 0, 0), size));
  let down = length(vorticity_at(c - vec3(0, 1, 0), size));
  let up = length(vorticity_at(c + vec3(0, 1, 0), size));
  let back = length(vorticity_at(c - vec3(0, 0, 1), size));
  let front = length(vorticity_at(c + vec3(0, 0, 1), size));
  let eta = vec3(right - left, up - down, front - back);
  let eta_len = length(eta);
  if (eta_len < 1e-4) {
    return vec3<f32>(0.0);
  }
  return cross(eta / eta_len, omega);
}

// Central difference of density in texel units. A sharp 0-to-1 edge is about 1.
fn density_edge(uvw: vec3<f32>) -> f32 {
  let texel = 1.0 / vec3<f32>(textureDimensions(density_in));
  let dx = textureSampleLevel(density_in, density_sampler, uvw + vec3(texel.x, 0.0, 0.0), 0.0).r
    - textureSampleLevel(density_in, density_sampler, uvw - vec3(texel.x, 0.0, 0.0), 0.0).r;
  let dy = textureSampleLevel(density_in, density_sampler, uvw + vec3(0.0, texel.y, 0.0), 0.0).r
    - textureSampleLevel(density_in, density_sampler, uvw - vec3(0.0, texel.y, 0.0), 0.0).r;
  let dz = textureSampleLevel(density_in, density_sampler, uvw + vec3(0.0, 0.0, texel.z), 0.0).r
    - textureSampleLevel(density_in, density_sampler, uvw - vec3(0.0, 0.0, texel.z), 0.0).r;
  return length(vec3(dx, dy, dz));
}

// Between advection and projection. Confinement sharpens spin the semi-Lagrangian
// step smoothed out. Curl noise adds divergence-free eddies at the voxel scale.
// Curl is masked by |grad(density)| so the wisps sit on the surface, not the core.
// Both are masked to the smoke, and the emitter overwrites the source afterward.
@compute @workgroup_size(8, 8, 4)
fn confine(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
  let id = sparse_id(global_id, local_id, workgroup_id);
  let size_u = textureDimensions(confine_velocity);
  let size = vec3<i32>(size_u);
  let c = vec3<i32>(id);
  if (any(c >= size)) {
    return;
  }

  var vel = textureLoad(confine_velocity, c, 0).xyz;
  // Density lives on the fine grid. Sample it in the same normalized space as the velocity cell.
  let uvw = (vec3<f32>(c) + 0.5) / vec3<f32>(size);
  let density = textureSampleLevel(density_in, density_sampler, uvw, 0.0).r;
  let mask = smoothstep(0.04, 0.22, density);
  var force = vec3<f32>(0.0);
  force.y += turbulence.buoyancy * density;
  if (turbulence.noise > 0.0) {
    var kick = turbulence.noise * curl_noise(vec3<f32>(id), turbulence.time);
    kick *= density_edge(uvw);
    let kick_len = length(kick);
    if (kick_len > 1.25) {
      kick *= 1.25 / kick_len;
    }
    force += kick;
  }
  if (turbulence.confinement > 0.0) {
    var spin = turbulence.confinement * confine_force(c, size);
    let spin_len = length(spin);
    if (spin_len > 4.0) {
      spin *= 4.0 / spin_len;
    }
    force += spin;
  }
  vel += turbulence.dt * mask * force;
  textureStore(velocity_out, c, vec4(vel, 0.0));
}
