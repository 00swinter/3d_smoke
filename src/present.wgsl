// One step per visual voxel. 448 covers the diagonal of a 256³ volume.
const SIGMA = 16.0;
const MAX_STEPS = 448;
const SHADOW_STEPS = 8;
const SHADOW_STEP = 1.0 / 16.0;
const SHADOW_SIGMA = 32.0;
const LIGHT_COLOR = vec3(1.0, 0.94, 0.86);
const AMBIENT_COLOR = vec3(0.02, 0.025, 0.04);

struct Camera {
  pos: vec3<f32>,
  right: vec3<f32>,
  up: vec3<f32>,
  forward: vec3<f32>,
}

@group(0) @binding(0) var screen: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var density_in: texture_3d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var<uniform> camera: Camera;

// Slab test against the unit cube. x is tNear, y is tFar.
fn cube_span(origin: vec3<f32>, dir: vec3<f32>) -> vec2<f32> {
  let inv = 1.0 / dir;
  let t0 = (vec3(-0.5) - origin) * inv;
  let t1 = (vec3(0.5) - origin) * inv;
  let t_min = min(t0, t1);
  let t_max = max(t0, t1);
  let t_near = max(max(t_min.x, t_min.y), t_min.z);
  let t_far = min(min(t_max.x, t_max.y), t_max.z);
  return vec2(t_near, t_far);
}

// Interleaved gradient noise in [0, 1). Breaks up the march into per-pixel phases.
fn interleaved_gradient(coord: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(coord, vec2(0.06711056, 0.00583715))));
}

fn light_transmittance(world: vec3<f32>) -> f32 {
  let light_dir = normalize(vec3(0.5, 1.0, 0.3));
  var tau_light = 0.0;
  var pos = world;
  for (var step = 0; step < SHADOW_STEPS; step++) {
    pos += light_dir * SHADOW_STEP;
    let uvw = pos + vec3(0.5);
    if (any(uvw <= vec3(0.0)) || any(uvw >= vec3(1.0))) {
      break;
    }
    tau_light += textureSampleLevel(density_in, linear_sampler, uvw, 0.0).r * SHADOW_STEP;
  }
  return exp(-tau_light * SHADOW_SIGMA);
}

@compute @workgroup_size(8, 8)
fn present(@builtin(global_invocation_id) id: vec3<u32>) {
  let screen_size = textureDimensions(screen);
  if (id.x >= screen_size.x || id.y >= screen_size.y) {
    return;
  }

  let size = vec2<f32>(screen_size);
  // Screen UV in [-1, 1], aspect-corrected, with +y up.
  var uv = (vec2<f32>(id.xy) + 0.5) / size * 2.0 - 1.0;
  uv.x *= size.x / size.y;
  uv.y = -uv.y;

  let ray_dir = normalize(camera.forward + camera.right * uv.x + camera.up * uv.y);
  let hit = cube_span(camera.pos, ray_dir);
  let t_near = max(hit.x, 0.0);
  let t_far = hit.y;
  if (t_near >= t_far) {
    textureStore(screen, vec2<i32>(id.xy), vec4(0.0, 0.0, 0.0, 1.0));
    return;
  }

  // Grid index 0 is the bottom, so world Y maps straight into the texture.
  let step_size = 1.0 / f32(textureDimensions(density_in).x);
  var t = t_near + step_size * interleaved_gradient(vec2<f32>(id.xy));
  var transmittance = 1.0;
  var accum = vec3(0.0);
  for (var step = 0; step < MAX_STEPS; step++) {
    if (t >= t_far || transmittance < 0.01) {
      break;
    }
    let world = camera.pos + ray_dir * t;
    let uvw = world + vec3(0.5);
    let voxel = textureSampleLevel(density_in, linear_sampler, uvw, 0.0);
    let density = voxel.r;
    let step_transmittance = exp(-density * SIGMA * step_size);
    if (density > 0.001) {
      // gba is density * color, so the ratio is the brush hue after filtering.
      let albedo = clamp(voxel.gba / density, vec3(0.0), vec3(1.0));
      let scattering = albedo * (LIGHT_COLOR * light_transmittance(world) + AMBIENT_COLOR);
      accum += transmittance * (1.0 - step_transmittance) * scattering;
    }
    transmittance *= step_transmittance;
    t += step_size;
  }

  textureStore(screen, vec2<i32>(id.xy), vec4(accum, 1.0));
}
