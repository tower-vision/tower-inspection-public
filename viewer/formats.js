/** Lectura local de nubes PLY y de posiciones de cámaras COLMAP. */

const types = {
  char: [1, 'getInt8'], int8: [1, 'getInt8'],
  uchar: [1, 'getUint8'], uint8: [1, 'getUint8'],
  short: [2, 'getInt16'], int16: [2, 'getInt16'],
  ushort: [2, 'getUint16'], uint16: [2, 'getUint16'],
  int: [4, 'getInt32'], int32: [4, 'getInt32'],
  uint: [4, 'getUint32'], uint32: [4, 'getUint32'],
  float: [4, 'getFloat32'], float32: [4, 'getFloat32'],
  double: [8, 'getFloat64'], float64: [8, 'getFloat64'],
};

/** Lee vértices y colores en PLY ASCII o binario, sin cargar las caras. */
export function parsePLY(buffer) {
  const header = new TextDecoder().decode(new Uint8Array(buffer, 0, Math.min(buffer.byteLength, 1048576)));
  const end = /^end_header[ \t]*\r?\n/m.exec(header);
  if (!header.startsWith('ply\n') && !header.startsWith('ply\r\n')) throw new Error('El archivo no es un PLY válido.');
  if (!end) throw new Error('El encabezado PLY está incompleto.');
  const headerText = header.slice(0, end.index + end[0].length);
  // El encabezado puede contener comentarios UTF-8: el offset es en bytes.
  const offset = new TextEncoder().encode(headerText).byteLength;
  const elements = [];
  let format;
  for (const line of headerText.split(/\r?\n/)) {
    const fields = line.trim().split(/\s+/);
    if (fields[0] === 'format') format = fields[1];
    if (fields[0] === 'element') {
      const count = Number(fields[2]);
      if (!Number.isSafeInteger(count) || count < 0) throw new Error('Cantidad de elementos PLY inválida.');
      elements.push({ name: fields[1], count, properties: [] });
    }
    if (fields[0] === 'property') {
      if (!elements.length) throw new Error('Propiedad PLY sin elemento.');
      const property = fields[1] === 'list'
        ? { list: true, countType: fields[2], type: fields[3], name: fields[4] }
        : { type: fields[1], name: fields[2] };
      if (!types[property.type] || (property.list && !types[property.countType])) throw new Error('Tipo de propiedad PLY no soportado.');
      elements.at(-1).properties.push(property);
    }
  }
  const vertex = elements.find(element => element.name === 'vertex');
  if (!vertex || vertex.count === 0) throw new Error('El PLY no contiene puntos.');
  if (vertex.count > 20000000) throw new Error('El archivo supera el límite de 20 millones de puntos.');
  if (!['x', 'y', 'z'].every(name => vertex.properties.some(p => p.name === name && !p.list))) throw new Error('Faltan las coordenadas x, y, z del PLY.');
  const positions = new Float64Array(vertex.count * 3);
  const colors = new Uint8Array(vertex.count * 3);
  let read;
  if (format === 'ascii') {
    const tokens = new TextDecoder().decode(new Uint8Array(buffer, offset)).matchAll(/\S+/g);
    read = () => {
      const token = tokens.next();
      if (token.done) throw new Error('El PLY está truncado.');
      return Number(token.value[0]);
    };
  } else if (format === 'binary_little_endian' || format === 'binary_big_endian') {
    const view = new DataView(buffer);
    const little = format === 'binary_little_endian';
    let cursor = offset;
    read = type => {
      const [bytes, getter] = types[type];
      if (cursor + bytes > buffer.byteLength) throw new Error('El PLY binario está truncado.');
      const value = view[getter](cursor, little);
      cursor += bytes;
      return value;
    };
  } else throw new Error('Formato PLY no soportado. Usá ASCII o binario.');

  const coordinateKeys = ['x', 'y', 'z'];
  const colorKeys = [['red', 'r'], ['green', 'g'], ['blue', 'b']];
  const coordinateIndices = coordinateKeys.map(key => vertex.properties.findIndex(p => p.name === key));
  const colorIndices = colorKeys.map(keys => vertex.properties.findIndex(p => keys.includes(p.name)));
  let valid = 0;
  for (const element of elements) {
    for (let row = 0; row < element.count; row++) {
      const values = [];
      for (const property of element.properties) {
        if (property.list) {
          const length = read(property.countType);
          if (!Number.isSafeInteger(length) || length < 0 || length > 10000000) throw new Error('Lista PLY inválida.');
          for (let i = 0; i < length; i++) read(property.type);
          values.push(null);
        } else values.push(read(property.type));
      }
      if (element !== vertex) continue;
      const xyz = coordinateIndices.map(index => values[index]);
      if (!xyz.every(Number.isFinite)) continue;
      positions.set(xyz, valid * 3);
      for (let j = 0; j < 3; j++) {
        const index = colorIndices[j];
        let color = index < 0 ? [195, 217, 230][j] : values[index];
        if (index >= 0 && /float|double/.test(vertex.properties[index].type) && color >= 0 && color <= 1) color *= 255;
        colors[valid * 3 + j] = Number.isFinite(color) ? Math.max(0, Math.min(255, Math.round(color))) : 200;
      }
      valid++;
    }
    if (element === vertex) break;
  }
  if (!valid) throw new Error('El PLY no contiene coordenadas finitas.');
  return { positions: positions.subarray(0, valid * 3), colors: colors.subarray(0, valid * 3), count: valid, skipped: vertex.count - valid };
}

/** Calcula el centro óptico mundial C = -Rᵀt a partir de la pose COLMAP. */
export function poseCenter(q, t) {
  const norm = Math.hypot(...q);
  if (!norm || ![...q, ...t].every(Number.isFinite)) throw new Error('Pose de cámara inválida.');
  const [w, x, y, z] = q.map(value => value / norm);
  return [
    -((1 - 2 * (y*y + z*z)) * t[0] + 2 * (x*y + z*w) * t[1] + 2 * (x*z - y*w) * t[2]),
    -(2 * (x*y - z*w) * t[0] + (1 - 2 * (x*x + z*z)) * t[1] + 2 * (y*z + x*w) * t[2]),
    -(2 * (x*z + y*w) * t[0] + 2 * (y*z - x*w) * t[1] + (1 - 2 * (x*x + y*y)) * t[2]),
  ];
}

/** Lee images.bin, images.txt o JSON con una lista de centros [x,y,z]. */
export function parseCameras(buffer, filename) {
  let positions = [];
  if (filename.toLowerCase().endsWith('.json')) {
    const data = JSON.parse(new TextDecoder().decode(buffer));
    const rows = Array.isArray(data) ? data : data.positions ?? data.cameras;
    if (!Array.isArray(rows)) throw new Error('El JSON debe contener positions: [[x,y,z], …].');
    positions = rows.map(row => Array.isArray(row) ? row : row.position ?? row.center);
  } else if (filename.toLowerCase().endsWith('.txt')) {
    const lines = new TextDecoder().decode(buffer).split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line || line.startsWith('#')) continue;
      const values = line.split(/\s+/);
      if (values.length < 10) throw new Error('Se necesita images.txt de COLMAP, no cameras.txt.');
      positions.push(poseCenter(values.slice(1, 5).map(Number), values.slice(5, 8).map(Number)));
      i++; // La segunda línea de cada imagen contiene sus observaciones 2D.
    }
  } else if (filename.toLowerCase().endsWith('.bin')) {
    const view = new DataView(buffer);
    let cursor = 0;
    const uint64 = () => {
      if (cursor + 8 > buffer.byteLength) throw new Error('images.bin está truncado.');
      const value = Number(view.getBigUint64(cursor, true)); cursor += 8;
      if (!Number.isSafeInteger(value)) throw new Error('Cantidad inválida en images.bin.');
      return value;
    };
    const count = uint64();
    if (count > buffer.byteLength / 73) throw new Error('No es un images.bin válido de COLMAP.');
    for (let i = 0; i < count; i++) {
      if (cursor + 64 > buffer.byteLength) throw new Error('images.bin está truncado.');
      cursor += 4;
      const q = Array.from({ length: 4 }, () => { const value = view.getFloat64(cursor, true); cursor += 8; return value; });
      const t = Array.from({ length: 3 }, () => { const value = view.getFloat64(cursor, true); cursor += 8; return value; });
      cursor += 4;
      while (cursor < buffer.byteLength && view.getUint8(cursor) !== 0) cursor++;
      cursor++;
      const points = uint64();
      cursor += points * 24;
      if (cursor > buffer.byteLength) throw new Error('images.bin está truncado.');
      positions.push(poseCenter(q, t));
    }
    if (cursor !== buffer.byteLength) throw new Error('El archivo no coincide con el formato images.bin.');
  } else throw new Error('Usá images.bin, images.txt o un JSON de posiciones.');
  return validateCameras(positions);
}

/** Valida una posición por cada imagen registrada, no por calibración. */
export function validateCameras(positions) {
  if (!Array.isArray(positions) || !positions.length || !positions.every(p => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite))) throw new Error('No hay posiciones de cámaras válidas.');
  return positions;
}

/** Promedia todas las posiciones de cámaras, con igual peso por imagen. */
export function cameraCentroid(positions) {
  validateCameras(positions);
  const center = [0, 0, 0];
  // El promedio incremental evita acumular sumas de coordenadas grandes.
  positions.forEach((point, i) => point.forEach((value, j) => { center[j] += (value - center[j]) / (i + 1); }));
  return center;
}

/** Cuenta por búsqueda binaria los puntos dentro de un radio inclusivo. */
export function countInside(sortedDistances, radius) {
  let lo = 0, hi = sortedDistances.length;
  const squared = radius * radius;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (sortedDistances[mid] <= squared) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
