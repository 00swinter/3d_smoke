struct Camera {
  pos: vec3<f32>,
  right: vec3<f32>,
  up: vec3<f32>,
  forward: vec3<f32>,
  prev_pos: vec3<f32>,
  prev_right: vec3<f32>,
  prev_up: vec3<f32>,
  prev_forward: vec3<f32>,
}

struct FrameInfo {
  frame: f32,
  history_mix: f32,
  occ_dim: u32,
  pad: u32,
}

const LINE_COLOR = vec3(1.0, 0.1, 0.03);
const CORNER_ARM = 0.16;
const FLOOR_Y = -0.5;

@group(0) @binding(0) var screen: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var half_color: texture_2d<f32>;
@group(0) @binding(2) var history_in: texture_2d<f32>;
@group(0) @binding(3) var history_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var<uniform> camera: Camera;
@group(0) @binding(6) var<uniform> frame: FrameInfo;
@group(0) @binding(7) var density_in: texture_3d<f32>;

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

fn floor_t(ro: vec3<f32>, rd: vec3<f32>) -> f32 {
  if (abs(rd.y) < 1e-5) {
    return -1.0;
  }
  let t = (FLOOR_Y - ro.y) / rd.y;
  return select(-1.0, t, t > 0.0);
}

fn ray_segment(ro: vec3<f32>, rd: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec2<f32> {
  let ab = b - a;
  let ao = ro - a;
  let ab_d = dot(ab, rd);
  let denom = dot(ab, ab) - ab_d * ab_d;
  var s = 0.0;
  if (denom > 1e-8) {
    s = clamp((dot(ao, ab) - dot(ao, rd) * ab_d) / denom, 0.0, 1.0);
  }
  let t = s * ab_d - dot(ao, rd);
  if (t <= 0.0) {
    return vec2(-1.0, 1e9);
  }
  return vec2(t, length(ao + rd * t - ab * s));
}

// Short red arms at each corner of the unit cube. x is t, y is coverage.
fn corner_mark(ro: vec3<f32>, rd: vec3<f32>, screen_h: f32) -> vec2<f32> {
  var best_t = 1e9;
  var best_cov = 0.0;
  for (var i = 0u; i < 8u; i++) {
    let corner = vec3(
      select(-0.5, 0.5, (i & 1u) != 0u),
      select(-0.5, 0.5, (i & 2u) != 0u),
      select(-0.5, 0.5, (i & 4u) != 0u),
    );
    let inward = -sign(corner);
    for (var axis = 0u; axis < 3u; axis++) {
      var end = corner;
      if (axis == 0u) {
        end.x += inward.x * CORNER_ARM;
      } else if (axis == 1u) {
        end.y += inward.y * CORNER_ARM;
      } else {
        end.z += inward.z * CORNER_ARM;
      }
      let hit = ray_segment(ro, rd, corner, end);
      if (hit.x <= 0.0) {
        continue;
      }
      let radius = max(hit.x, 0.02) * 2.0 / max(screen_h, 1.0) * 1.35;
      if (hit.y >= radius) {
        continue;
      }
      let cov = 1.0 - smoothstep(radius * 0.2, radius, hit.y);
      if (hit.x < best_t - 1e-4) {
        best_t = hit.x;
        best_cov = cov;
      } else if (hit.x < best_t + 1e-3) {
        best_cov = max(best_cov, cov);
        best_t = min(best_t, hit.x);
      }
    }
  }
  if (best_cov <= 0.0) {
    return vec2(-1.0, 0.0);
  }
  return vec2(best_t, best_cov);
}

// Smoke between the camera and a corner arm. 1 means the mark is fully visible.
fn cover_to(ro: vec3<f32>, rd: vec3<f32>, t_line: f32) -> f32 {
  let span = cube_span(ro, rd);
  let t0 = max(span.x, 0.0);
  let t1 = min(span.y, t_line);
  if (t0 >= t1) {
    return 1.0;
  }
  let step = 0.05;
  var tau = 0.0;
  var t = t0;
  for (var i = 0; i < 28; i++) {
    if (t >= t1) {
      break;
    }
    let uvw = ro + rd * t + vec3(0.5);
    if (all(uvw > vec3(0.0)) && all(uvw < vec3(1.0))) {
      tau += textureSampleLevel(density_in, linear_sampler, uvw, 0.0).r;
    }
    t += step;
  }
  return exp(-tau * step * 16.0);
}

// Full-resolution upsample. History is reprojected with the previous camera and
// clamped to the current half-res neighborhood so the gradient-noise jitter settles
// without ghosting a camera move.
@compute @workgroup_size(8, 8)
fn temporal(@builtin(global_invocation_id) id: vec3<u32>) {
  let screen_size = textureDimensions(screen);
  if (id.x >= screen_size.x || id.y >= screen_size.y) {
    return;
  }

  let size = vec2<f32>(screen_size);
  var plane = (vec2<f32>(id.xy) + 0.5) / size * 2.0 - 1.0;
  plane.x *= size.x / size.y;
  plane.y = -plane.y;
  let ray_dir = normalize(camera.forward + camera.right * plane.x + camera.up * plane.y);

  let uv01 = (vec2<f32>(id.xy) + 0.5) / size;
  let current = textureSampleLevel(half_color, linear_sampler, uv01, 0.0);
  let half_size = vec2<i32>(textureDimensions(half_color));
  let nearest = clamp(vec2<i32>(uv01 * vec2<f32>(half_size)), vec2<i32>(0), half_size - 1);
  let depth = textureLoad(half_color, nearest, 0).a;

  var nmin = current.rgb;
  var nmax = current.rgb;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let coord = clamp(nearest + vec2<i32>(x, y), vec2<i32>(0), half_size - 1);
      let sample = textureLoad(half_color, coord, 0).rgb;
      nmin = min(nmin, sample);
      nmax = max(nmax, sample);
    }
  }

  var color = current.rgb;
  if (frame.history_mix > 0.0 && depth >= 0.0) {
    let world = camera.pos + ray_dir * depth;
    let to_point = world - camera.prev_pos;
    let cz = dot(to_point, camera.prev_forward);
    if (cz > 0.01) {
      let aspect = size.x / size.y;
      let plane_x = dot(to_point, camera.prev_right) / cz;
      let plane_y = dot(to_point, camera.prev_up) / cz;
      let hist_uv = vec2(plane_x / aspect, -plane_y) * 0.5 + 0.5;
      if (all(hist_uv > vec2(0.0)) && all(hist_uv < vec2(1.0))) {
        let history = textureSampleLevel(history_in, linear_sampler, hist_uv, 0.0).rgb;
        let clamped = clamp(history, nmin, nmax);
        color = mix(current.rgb, clamped, frame.history_mix);
      }
    }
  }

  textureStore(history_out, vec2<i32>(id.xy), vec4(color, depth));

  // Corner ticks are drawn after history so a camera move doesn't streak them.
  let mark = corner_mark(camera.pos, ray_dir, size.y);
  if (mark.y > 0.0) {
    let ground = floor_t(camera.pos, ray_dir);
    if (ground < 0.0 || mark.x <= ground + 0.004) {
      color = mix(color, LINE_COLOR, mark.y * cover_to(camera.pos, ray_dir, mark.x));
    }
  }
  textureStore(screen, vec2<i32>(id.xy), vec4(color, 1.0));
}
