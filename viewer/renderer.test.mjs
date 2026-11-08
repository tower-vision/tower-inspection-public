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
  const c = Math.cos(viewer.yaw), s = Math.sin(viewer.yaw), a = Math.cos(viewer.pitch), b = Math.sin(viewer.pitch);
  const rotated = [[c, 0, s], [b * s, a, -b * c], [-a * s, b, a * c]].map(row => row.reduce((sum, value, j) => sum + value * p[j], 0));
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
  viewer.yaw = .8; viewer.pitch = -.4; viewer.pan = [.2, -.15]; viewer.distance = 5;
  for (const point of points) assert.deepEqual(viewer.pickPoint(...screenPoint(viewer, point)), point);
  assert.equal(viewer.pickPoint(36, 21), null);
  viewer.setCenter([0, 0, 0]);
  viewer.crop(true, 0);
  assert.equal(viewer.pickPoint(...screenPoint(viewer, points[1])), null);
  assert.deepEqual(viewer.pickPoint(...screenPoint(viewer, points[0])), points[0]);
});

test('picking overlapping points chooses the front point and ignores points behind the eye', () => {
  const viewer = makeViewer([[0, 0, -1], [0, 0, 1], [0, 0, 20]]);
  viewer.yaw = 0; viewer.pitch = 0; viewer.pan = [0, 0];
  viewer.distance = .5;
  assert.deepEqual(viewer.pickPoint(435, 320), [0, 0, 1]);
});

test('changing center preserves screen positions and supports repeated selection', () => {
  const viewer = makeViewer(points, [], [1, 2, 3]);
  viewer.yaw = .8; viewer.pitch = -.4; viewer.pan = [.2, -.15]; viewer.distance = 5;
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
  const before = [viewer.yaw, viewer.pitch, ...viewer.pan];
  const feedback = [];
  viewer.canvas.addEventListener('viewer-navigation', event => feedback.push(event.detail));
  pointer(viewer, 'pointerdown');
  pointer(viewer, 'pointermove', { clientX: 437, clientY: 321 });
  assert.deepEqual([viewer.yaw, viewer.pitch, ...viewer.pan], before);
  assert.equal(feedback.length, 0);
  pointer(viewer, 'pointermove', { clientX: 455 });
  assert.notEqual(viewer.yaw, before[0]);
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
    const before = screenPoint(viewer, viewer.center), yaw = viewer.yaw, pitch = viewer.pitch;
    pointer(viewer, 'pointerdown', setup);
    pointer(viewer, 'pointermove', { ...setup, clientX: 485, clientY: 290 });
    const after = screenPoint(viewer, viewer.center);
    assert.ok(Math.abs(after[0] - before[0] - 50) < 1e-6);
    assert.ok(Math.abs(after[1] - before[1] + 30) < 1e-6);
    assert.equal(viewer.yaw, yaw);
    assert.equal(viewer.pitch, pitch);
  }
});

test('rotation sensitivity scales with the viewport and vertical drags cannot flip the cloud', () => {
  const angles = [];
  for (const size of [300, 600]) {
    const viewer = makeViewer(points);
    viewer.canvas.clientWidth = size * 4 / 3;
    viewer.canvas.clientHeight = size;
    viewer.bindNavigation();
    pointer(viewer, 'pointerdown');
    pointer(viewer, 'pointermove', { clientX: 435 + size / 4 });
    angles.push(viewer.yaw);
    pointer(viewer, 'pointermove', { clientY: 100000 });
    assert.ok(viewer.pitch > 0 && viewer.pitch < Math.PI / 2);
    pointer(viewer, 'pointermove', { clientY: -100000 });
    assert.ok(viewer.pitch < 0 && viewer.pitch > -Math.PI / 2);
  }
  assert.equal(angles[0], angles[1]);
});

test('other pointers cannot interrupt a drag and cancellation clears its feedback', () => {
  for (const cancel of ['pointercancel', 'lostpointercapture', 'escape', 'cloud']) {
    const viewer = makeViewer(points);
    viewer.bindNavigation();
    const feedback = [];
    viewer.canvas.addEventListener('viewer-navigation', event => feedback.push(event.detail));
    pointer(viewer, 'pointerdown');
    pointer(viewer, 'pointermove', { clientX: 460 });
    const yaw = viewer.yaw;
    pointer(viewer, 'pointermove', { pointerId: 2, clientX: 700 });
    pointer(viewer, 'pointerup', { pointerId: 2 });
    assert.equal(viewer.yaw, yaw);
    assert.equal(feedback.at(-1).active, true);
    if (cancel === 'escape') viewer.canvas.dispatchEvent(Object.assign(new Event('keydown'), { key: 'Escape' }));
    else if (cancel === 'cloud') viewer.setCloud(viewer.cloud, []);
    else pointer(viewer, cancel);
    assert.equal(feedback.at(-1).active, false);
    const afterCancel = viewer.yaw;
    pointer(viewer, 'pointermove', { clientX: 600 });
    assert.equal(viewer.yaw, afterCancel);
  }
});
