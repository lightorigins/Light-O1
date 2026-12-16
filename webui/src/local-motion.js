import { Box3, Matrix4, Quaternion, Vector3 } from "three";

// HUMANOID22_V1 from light_deploy/action_tokenizer/fk.py, in representation order.
// [joint, parent, rest offset in the parent's frame (m)]
const skeleton = [
  ["pelvis", -1, [0, 0, 0]],
  ["left_hip", 0, [0.09, -0.08, 0]],
  ["right_hip", 0, [-0.09, -0.08, 0]],
  ["spine1", 0, [0, 0.13, 0]],
  ["left_knee", 1, [0, -0.42, 0]],
  ["right_knee", 2, [0, -0.42, 0]],
  ["spine2", 3, [0, 0.14, 0]],
  ["left_ankle", 4, [0, -0.41, 0]],
  ["right_ankle", 5, [0, -0.41, 0]],
  ["spine3", 6, [0, 0.06, 0]],
  ["left_foot", 7, [0, -0.06, 0.13]],
  ["right_foot", 8, [0, -0.06, 0.13]],
  ["neck", 9, [0, 0.21, 0]],
  ["left_collar", 9, [0.08, 0.06, 0]],
  ["right_collar", 9, [-0.08, 0.06, 0]],
  ["head", 12, [0, 0.09, 0.05]],
  ["left_shoulder", 13, [0.14, 0, 0]],
  ["right_shoulder", 14, [-0.14, 0, 0]],
  ["left_elbow", 16, [0.25, 0, 0]],
  ["right_elbow", 17, [-0.25, 0, 0]],
  ["left_wrist", 18, [0.24, 0, 0]],
  ["right_wrist", 19, [-0.24, 0, 0]],
];

function invalid(code) {
  throw Object.assign(new Error(`Invalid motion: ${code}`), { code });
}

function rounded(values) {
  return values.map((value) => Math.round(value * 1e5) / 1e5);
}

function localRotation(frame, offset) {
  const x = new Vector3().fromArray(frame, offset);
  const y = new Vector3().fromArray(frame, offset + 3);
  if (x.length() < 1e-8) invalid("values");
  x.normalize();
  y.addScaledVector(x, -x.dot(y));
  if (y.length() < 1e-8) invalid("values");
  y.normalize();
  // The compact representation stores the first two rows. makeBasis uses columns.
  return new Matrix4().makeBasis(x, y, new Vector3().crossVectors(x, y)).transpose();
}

// Browser equivalent of server.humanoid_preview.decode_human_action_for_web.
export function decodeMotion(data) {
  if (data?.representation !== "human_action_138_v1" || data.dim !== 138 || data.fps !== 20 ||
      !Array.isArray(data.motion) || !data.frames || data.frames !== data.motion.length) invalid("format");
  if (data.frames > 4096) invalid("length");

  const positions = [];
  const rotations = [];
  const bounds = new Box3();
  const root = new Vector3();
  const heading = new Matrix4();
  const previous = [];
  let yaw = 0;
  for (const row of data.motion) {
    if (!Array.isArray(row) || row.length !== 138) invalid("format");
    if (!row.every(Number.isFinite) || row[136] < 0 || row[136] > 1 ||
        row[137] < 0 || row[137] > 1) invalid("values");
    const frame = Float32Array.from(row);
    if (!frame.every(Number.isFinite)) invalid("values");

    // Translation uses the previous heading. Rotation includes this frame's yaw.
    root.add(new Vector3(frame[0], 0, frame[1]).applyMatrix4(heading));
    root.y = frame[2];
    if (!root.toArray().every((v) => Number.isFinite(Math.fround(v)))) invalid("values");
    // NumPy 2 accumulates the float32 yaw deltas in single precision.
    yaw = Math.fround(yaw + frame[3]);
    if (!Number.isFinite(yaw)) invalid("values");
    heading.makeRotationY(-yaw);
    heading.elements = heading.elements.map(Math.fround);

    const world = [];
    const points = [];
    const quaternions = [];
    for (const [joint, [, parent, offset]] of skeleton.entries()) {
      const transform = localRotation(frame, 4 + joint * 6);
      if (parent < 0) transform.premultiply(heading).setPosition(root);
      else transform.setPosition(...offset).premultiply(world[parent]);
      world.push(transform);
      const position = new Vector3().setFromMatrixPosition(transform);
      bounds.expandByPoint(position);
      points.push(rounded(position.toArray()));

      const q = new Quaternion().setFromRotationMatrix(transform).normalize();
      if (previous[joint]?.dot(q) < 0) q.set(-q.x, -q.y, -q.z, -q.w);
      previous[joint] = q;
      quaternions.push(rounded([q.w, q.x, q.y, q.z]));
    }
    positions.push(points);
    rotations.push(quaternions);
  }
  return {
    representation: data.representation,
    skeleton_profile: "humanoid22_v1",
    joint_names: skeleton.map(([name]) => name),
    parents: skeleton.map(([, parent]) => parent),
    fps: data.fps,
    num_frames: data.frames,
    positions,
    rootTranslation: positions.map((points) => points[0]),
    rotations,
    bounds: { min: rounded(bounds.min.toArray()), max: rounded(bounds.max.toArray()) },
    decode_source: "compact_fk_humanoid22_v1",
  };
}
