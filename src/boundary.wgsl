@group(0) @binding(0) var velocity_in: texture_3d<f32>;
@group(0) @binding(1) var velocity_out: texture_storage_3d<rgba32float, write>;

// One-way zero-gradient outflow. Floor is a slip wall. The other five faces copy
// the interior velocity, then reject any normal that would blow back in.
// Corners step inward on every open axis and apply each face clamp together.
@compute @workgroup_size(4, 4, 4)
fn boundary(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = textureDimensions(velocity_in);
  if (any(id >= size)) {
    return;
  }

  let c = vec3<i32>(id);
  let max_i = vec3<i32>(size) - 1;
  var src = c;
  if (c.x == 0) {
    src.x = c.x + 1;
  } else if (c.x == max_i.x) {
    src.x = c.x - 1;
  }
  if (c.z == 0) {
    src.z = c.z + 1;
  } else if (c.z == max_i.z) {
    src.z = c.z - 1;
  }
  if (c.y == max_i.y) {
    src.y = c.y - 1;
  }

  var vel = textureLoad(velocity_in, src, 0).xyz;
  if (c.x == 0) {
    vel.x = min(vel.x, 0.0);
  } else if (c.x == max_i.x) {
    vel.x = max(vel.x, 0.0);
  }
  if (c.z == 0) {
    vel.z = min(vel.z, 0.0);
  } else if (c.z == max_i.z) {
    vel.z = max(vel.z, 0.0);
  }
  if (c.y == max_i.y) {
    vel.y = max(vel.y, 0.0);
  }
  if (c.y == 0) {
    vel.y = 0.0;
  }
  textureStore(velocity_out, c, vec4(vel, 0.0));
}
