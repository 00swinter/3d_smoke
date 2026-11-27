@group(0) @binding(0) var velocity: texture_3d<f32>;
@group(0) @binding(1) var divergence_out: texture_storage_3d<r32float, write>;

fn velocity_at(coord: vec3<i32>, size: vec3<i32>) -> vec3<f32> {
  if (any(coord < vec3<i32>(0)) || any(coord >= size)) {
    return vec3<f32>(0.0);
  }
  return textureLoad(velocity, coord, 0).xyz;
}

// Pass C. Central difference, solid walls outside the grid.
@compute @workgroup_size(4, 4, 4)
fn divergence(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = vec3<i32>(textureDimensions(velocity));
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
  let div = 0.5 * ((right.x - left.x) + (up.y - down.y) + (front.z - back.z));
  textureStore(divergence_out, c, vec4(div));
}
