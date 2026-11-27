const STEP_SIZE = 1.0 / 128.0;
const SIGMA = 16.0;
const MAX_STEPS = 256;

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
  var t = t_near;
  var transmittance = 1.0;
  for (var step = 0; step < MAX_STEPS; step++) {
    if (t >= t_far || transmittance < 0.01) {
      break;
    }
    let world = camera.pos + ray_dir * t;
    let uvw = world + vec3(0.5);
    let density = textureSampleLevel(density_in, linear_sampler, uvw, 0.0).r;
    transmittance *= exp(-density * SIGMA * STEP_SIZE);
    t += STEP_SIZE;
  }

  let smoke = 1.0 - transmittance;
  textureStore(screen, vec2<i32>(id.xy), vec4(vec3(smoke), 1.0));
}
