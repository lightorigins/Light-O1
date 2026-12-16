import assert from "node:assert/strict";
import test from "node:test";
import { decodeMotion } from "../src/local-motion.js";

function sample(frames = 1) {
  return {
    representation: "human_action_138_v1",
    dim: 138,
    fps: 20,
    frames,
    motion: Array.from({ length: frames }, () => [
      0, 0, 1, 0,
      ...Array(22).fill([1, 0, 0, 0, 1, 0]).flat(),
      0, 1,
    ]),
  };
}

test("root moves in the previous heading, joints rotate in the new one", () => {
  const input = sample(2);
  input.motion[0][0] = input.motion[1][0] = 1;
  input.motion[0][3] = Math.PI / 2;
  const result = decodeMotion(input);
  assert.equal(result.num_frames, 2);
  assert.equal(result.fps, 20);
  assert.deepEqual(result.rootTranslation, [[1, 1, 0], [1, 1, 1]]);
  assert.deepEqual(result.rotations[0][0], [0.70711, 0, -0.70711, 0]);
  assert.equal(result.joint_names[20], "left_wrist");
  assert.deepEqual(result.positions[1][20], [1, 1.39, 1.71]);
});

test("parent-local rotations are rows and propagate to descendants", () => {
  const input = sample();
  input.motion[0].splice(4 + 6 * 16, 6, 0, -2, 0, 1, 2, 0);
  const result = decodeMotion(input);
  assert.deepEqual(result.positions[0][20], [0.22, 1.88, 0]);
  assert.deepEqual(result.rotations[0][20], [0.70711, 0, 0, 0.70711]);
  assert.deepEqual(result.bounds.max, [0.22, 1.88, 0.13]);
});

test("quaternion signs stay continuous through a full turn", () => {
  const input = sample(8);
  for (const row of input.motion) row[3] = Math.PI / 4;
  const { rotations } = decodeMotion(input);
  for (let i = 1; i < rotations.length; i++) {
    const previous = rotations[i - 1][0];
    const dot = rotations[i][0].reduce((sum, value, j) => sum + value * previous[j], 0);
    assert.ok(dot > 0.9);
  }
});

test("reject legacy, mismatched, empty or oversized responses", () => {
  for (const patch of [
    { representation: undefined }, { representation: "legacy" }, { dim: 274 },
    { fps: 30 }, { frames: 2 }, { motion: [Array(274).fill(0)] }, sample(0),
  ]) {
    assert.throws(() => decodeMotion({ ...sample(), ...patch }), { code: "format" });
  }
  assert.throws(() => decodeMotion({ ...sample(), frames: 4097, motion: Array(4097) }), { code: "length" });
});

test("reject invalid scalar types, float32 overflow, invalid hands and degenerate rotations", () => {
  for (const [index, value] of [
    [0, null], [1, "1"], [2, Infinity], [3, NaN], [0, 1e60],
    [136, -0.1], [137, 2], [4, 0], [8, 0],
  ]) {
    const input = sample();
    input.motion[0][index] = value;
    assert.throws(() => decodeMotion(input), { code: "values" });
  }
  for (const index of [0, 3]) {
    const input = sample(2);
    for (const row of input.motion) row[index] = 2e38;
    assert.throws(() => decodeMotion(input), { code: "values" });
  }
});
