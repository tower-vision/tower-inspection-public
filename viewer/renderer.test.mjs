import assert from 'node:assert/strict';
import test from 'node:test';
import { PointViewer } from './renderer.js';

function makeViewer(points, cameras = [], up = [0, 1, 0]) {
  const viewer = Object.create(PointViewer.prototype);
  viewer.canvas = Object.assign(new EventTarget(), {
    clientWidth: 800, clientHeight: 600,
    getBoundingClientRect: () => ({ left: 35, top: 20, width: 800, height: 600 }),
    focus() {}, setPointerCapture() {},
  });
  viewer.upload = () => {};
  viewer.invalidate = () => {};
  viewer.pointSize = 2;
  viewer.navigationMode = 'rotate';
  viewer.setCloud({ count: points.length, positions: new Float64Array(points.flat()), colors: new Uint8Array(points.length * 3) }, cameras, up);
  return viewer;
}

// Projection written as matrix operations to check picking and pivot changes.
function screenPoint(viewer, point) {
  const p = viewer.basis.map(axis => axis.reduce((sum, value, j) => sum + (point[j] - viewer.center[j]) * value, 0) / viewer.scale);
  // Apply q * p * conjugate(q) independently of the renderer's matrix.
  const [x, y, z, w] = viewer.orientation;
  const cross = (a, b) => [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]];
  const uv = cross([x, y, z], p), uuv = cross([x, y, z], uv);
  const rotated = p.map((value, i) => value + 2 * (w * uv[i] + uuv[i]));
  const depth = viewer.distance - rotated[2];
  return [435 + (rotated[0] + viewer.pan[0]) * 300 * 2.41421356 / depth,
    320 - (rotated[1] + viewer.pan[1]) * 300 * 2.41421356 / depth];
}

const points = [[0, 0, 0], [2, 0, 0], [-2, 0, 0], [0, 3, 0], [0, 0, 4]];

function pointer(viewer, type, overrides = {}) {
  viewer.canvas.dispatchEvent(Object.assign(new Event(type), {
    clientX: 435, clientY: 320, button: 0, pointerId: 1, ...overrides,
  }));
}

test('manual center enables spherical cropping, including the boundary', () => {
  const viewer = makeViewer(points);
  assert.equal(viewer.hasCenter, false);
  assert.equal(viewer.crop(true, 0), points.length);
  viewer.setCenter([0, 0, 0]);
  assert.equal(viewer.hasCenter, true);
  assert.equal(viewer.crop(true, 0), 1);
  assert.equal(viewer.crop(true, 2), 3);
  assert.equal(viewer.crop(false, 2), points.length);
  assert.equal(viewer.maxRadius, 4);
  viewer.setCloud(viewer.cloud, []);
  assert.equal(viewer.hasCenter, false, 'a new cloud clears the manual center');
});

test('picking respects rotation, pan, zoom, canvas offset and visible crop', () => {
  const viewer = makeViewer(points);
  viewer.rotate(.8, -.4); viewer.rotate(-.3, 1.9); viewer.pan = [.2, -.15]; viewer.distance = 5;
  for (const point of points) assert.deepEqual(viewer.pickPoint(...screenPoint(viewer, point)), point);
  assert.equal(viewer.pickPoint(36, 21), null);
  viewer.setCenter([0, 0, 0]);
  viewer.crop(true, 0);
  assert.equal(viewer.pickPoint(...screenPoint(viewer, points[1])), null);
  assert.deepEqual(viewer.pickPoint(...screenPoint(viewer, points[0])), points[0]);
});

test('picking overlapping points chooses the front point and ignores points behind the eye', () => {
  const viewer = makeViewer([[0, 0, -1], [0, 0, 1], [0, 0, 20]]);
  viewer.orientation = [0, 0, 0, 1]; viewer.pan = [0, 0];
  viewer.distance = .5;
  assert.deepEqual(viewer.pickPoint(435, 320), [0, 0, 1]);
});

test('changing center preserves screen positions and supports repeated selection', () => {
  const viewer = makeViewer(points, [], [1, 2, 3]);
  viewer.rotate(.8, -.4); viewer.rotate(-.3, 1.9); viewer.pan = [.2, -.15]; viewer.distance = 5;
  const before = points.map(point => screenPoint(viewer, point));
  for (const center of [points[1], points[3], points[0]]) {
    viewer.setCenter(center);
    for (let i = 0; i < points.length; i++) {
      const after = screenPoint(viewer, points[i]);
      assert.ok(Math.hypot(after[0] - before[i][0], after[1] - before[i][1]) < 1e-6);
    }
  }
});

test('camera centroids still enable cropping and replace a manual center', () => {
  const viewer = makeViewer(points);
  viewer.setCenter(points[1]);
  viewer.setCloud(viewer.cloud, [[0, -1, 0], [0, 1, 0]]);
  assert.deepEqual(viewer.center, [0, 0, 0]);
  assert.equal(viewer.cameraCount, 2);
  assert.equal(viewer.crop(true, 2), 3);
});

test('selection clicks emit points, while dragging and cancelled gestures do not', () => {
  const viewer = makeViewer(points);
  viewer.bindNavigation();
  viewer.selectingCenter = true;
  const picked = [];
  viewer.canvas.addEventListener('viewer-center-picked', event => picked.push(event.detail));
  const [clientX, clientY] = screenPoint(viewer, points[0]);
  const pointer = (type, overrides = {}) => viewer.canvas.dispatchEvent(Object.assign(new Event(type), { clientX, clientY, button: 0, pointerId: 1, ...overrides }));
  pointer('pointerdown'); pointer('pointerup');
  assert.deepEqual(picked, [points[0]]);
  pointer('pointerdown'); pointer('pointermove', { clientX: clientX + 25 }); pointer('pointerup');
  pointer('pointerdown'); pointer('pointercancel'); pointer('pointerup');
  pointer('pointerdown', { shiftKey: true }); pointer('pointerup');
  pointer('pointerdown'); viewer.selectingCenter = false; pointer('pointerup');
  assert.equal(picked.length, 1);
});

test('small hand movements leave the view unchanged until a drag begins', () => {
  const viewer = makeViewer(points);
  viewer.bindNavigation();
  const before = [...viewer.orientation, ...viewer.pan];
  const feedback = [];
  viewer.canvas.addEventListener('viewer-navigation', event => feedback.push(event.detail));
  pointer(viewer, 'pointerdown');
  pointer(viewer, 'pointermove', { clientX: 437, clientY: 321 });
  assert.deepEqual([...viewer.orientation, ...viewer.pan], before);
  assert.equal(feedback.length, 0);
  pointer(viewer, 'pointermove', { clientX: 455 });
  assert.notDeepEqual(viewer.orientation, before.slice(0, 4));
  assert.equal(feedback.at(-1).active, true);
  assert.equal(feedback.at(-1).mode, 'rotate');
  pointer(viewer, 'pointerup', { clientX: 455 });
  assert.equal(feedback.at(-1).active, false);
});

test('pan mode and mouse shortcuts move the pivot with the pointer without rotating', () => {
  for (const setup of [{ mode: 'pan' }, { shiftKey: true }, { button: 2 }, { button: 1 }]) {
    const viewer = makeViewer(points);
    viewer.bindNavigation();
    if (setup.mode) viewer.navigationMode = setup.mode;
    const before = screenPoint(viewer, viewer.center), orientation = [...viewer.orientation];
    pointer(viewer, 'pointerdown', setup);
    pointer(viewer, 'pointermove', { ...setup, clientX: 485, clientY: 290 });
    const after = screenPoint(viewer, viewer.center);
    assert.ok(Math.abs(after[0] - before[0] - 50) < 1e-6);
    assert.ok(Math.abs(after[1] - before[1] + 30) < 1e-6);
    assert.deepEqual(viewer.orientation, orientation);
  }
});

test('rotation sensitivity scales with the viewport', () => {
  const orientations = [];
  for (const size of [300, 600]) {
    const viewer = makeViewer(points);
    viewer.canvas.clientWidth = size * 4 / 3;
    viewer.canvas.clientHeight = size;
    viewer.bindNavigation();
    pointer(viewer, 'pointerdown');
    pointer(viewer, 'pointermove', { clientX: 435 + size / 4 });
    orientations.push(viewer.orientation);
  }
  assert.deepEqual(orientations[0], orientations[1]);
});

function closeVector(actual, expected, tolerance = 1e-10) {
  assert.equal(actual.length, expected.length);
  actual.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) < tolerance,
    `component ${i}: expected ${expected[i]}, got ${value}`));
}

function dragBy(viewer, dx, dy) {
  pointer(viewer, 'pointerdown');
  pointer(viewer, 'pointermove', { clientX: 435 + dx, clientY: 320 + dy });
  pointer(viewer, 'pointerup', { clientX: 435 + dx, clientY: 320 + dy });
}

test('vertical drags continue through the poles and complete multiple full turns', () => {
  const viewer = makeViewer(points);
  viewer.bindNavigation();
  const before = viewer.rotationMatrix;
  const p = viewer.rotatePoint([0, 0, 1]);
  for (let step = 1; step <= 16; step++) {
    dragBy(viewer, 0, 150);
    const angle = step * Math.PI / 4;
    closeVector(viewer.rotatePoint([0, 0, 1]), [p[0],
      Math.cos(angle)*p[1] - Math.sin(angle)*p[2],
      Math.sin(angle)*p[1] + Math.cos(angle)*p[2]]);
  }
  closeVector(viewer.rotationMatrix, before);
});

test('horizontal and vertical drags use screen axes after arbitrary rotations', () => {
  for (const [dx, dy] of [[60, 0], [-60, 0], [0, 60], [0, -60]]) {
    const viewer = makeViewer(points);
    viewer.bindNavigation();
    viewer.rotate(.8, 1.9); viewer.rotate(-.7, .4);
    const p = viewer.rotatePoint([.2, .3, 1]);
    const angle = (dx || dy) * Math.PI / 600;
    dragBy(viewer, dx, dy);
    const expected = dx ? [Math.cos(angle)*p[0] + Math.sin(angle)*p[2], p[1],
      -Math.sin(angle)*p[0] + Math.cos(angle)*p[2]]
      : [p[0], Math.cos(angle)*p[1] - Math.sin(angle)*p[2],
        Math.sin(angle)*p[1] + Math.cos(angle)*p[2]];
    closeVector(viewer.rotatePoint([.2, .3, 1]), expected);
  }
});

test('front points follow the pointer right, left, down and up even when inverted', () => {
  for (const [dx, dy] of [[30, 0], [-30, 0], [0, 30], [0, -30]]) {
    const viewer = makeViewer(points);
    viewer.orientation = [1, 0, 0, 0];
    viewer.bindNavigation();
    dragBy(viewer, dx, dy);
    const p = viewer.rotatePoint([0, 0, -1]);
    if (dx) { assert.ok(p[0] * dx > 0); assert.ok(Math.abs(p[1]) < 1e-10); }
    if (dy) { assert.ok(p[1] * dy < 0); assert.ok(Math.abs(p[0]) < 1e-10); }
  }
});

test('diagonal rotation is reversible and remains stable after many gestures', () => {
  const viewer = makeViewer(points);
  const before = viewer.rotationMatrix;
  for (let i = 0; i < 10000; i++) { viewer.rotate(.013, -.021); viewer.rotate(-.013, .021); }
  closeVector(viewer.rotationMatrix, before);
  assert.ok(Math.abs(Math.hypot(...viewer.orientation) - 1) < 1e-14);
});

test('keyboard rotation crosses the poles and reset restores the initial view', () => {
  const viewer = makeViewer(points);
  viewer.bindNavigation();
  const before = viewer.rotationMatrix;
  const key = value => viewer.canvas.dispatchEvent(Object.assign(new Event('keydown'), { key: value }));
  for (let i = 0; i < 40; i++) key('ArrowDown');
  const p = makeViewer(points).rotatePoint([0, 0, 1]);
  closeVector(viewer.rotatePoint([0, 0, 1]), [p[0],
    Math.cos(4)*p[1] - Math.sin(4)*p[2], Math.sin(4)*p[1] + Math.cos(4)*p[2]]);
  for (let i = 0; i < 40; i++) key('ArrowUp');
  closeVector(viewer.rotationMatrix, before);
  key('ArrowLeft'); key('ArrowRight');
  closeVector(viewer.rotationMatrix, before);
  viewer.rotate(1.7, -2.1);
  key('f');
  assert.notDeepEqual(viewer.rotationMatrix, before);
  key('r');
  closeVector(viewer.rotationMatrix, before);
});

test('other pointers cannot interrupt a drag and cancellation clears its feedback', () => {
  for (const cancel of ['pointercancel', 'lostpointercapture', 'escape', 'cloud']) {
    const viewer = makeViewer(points);
    viewer.bindNavigation();
    const feedback = [];
    viewer.canvas.addEventListener('viewer-navigation', event => feedback.push(event.detail));
    pointer(viewer, 'pointerdown');
    pointer(viewer, 'pointermove', { clientX: 460 });
    const orientation = [...viewer.orientation];
    pointer(viewer, 'pointermove', { pointerId: 2, clientX: 700 });
    pointer(viewer, 'pointerup', { pointerId: 2 });
    assert.deepEqual(viewer.orientation, orientation);
    assert.equal(feedback.at(-1).active, true);
    if (cancel === 'escape') viewer.canvas.dispatchEvent(Object.assign(new Event('keydown'), { key: 'Escape' }));
    else if (cancel === 'cloud') viewer.setCloud(viewer.cloud, []);
    else pointer(viewer, cancel);
    assert.equal(feedback.at(-1).active, false);
    const afterCancel = [...viewer.orientation];
    pointer(viewer, 'pointermove', { clientX: 600 });
    assert.deepEqual(viewer.orientation, afterCancel);
  }
});
