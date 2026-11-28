// png-squeeze: squeeze a screenshot PNG losslessly into as few bytes as it can.
//
// The program reads every instance under /input/<id>/image.png (or
// MAKEFUN_INPUT_DIR) and writes /output/<id>/image.png (or
// MAKEFUN_OUTPUT_DIR), one run for the whole set, no network, nothing
// installed, deterministic: the same input always writes the same bytes.
//
// How it wins bytes, in order of size:
//   1. Colour type reduction — a palette (type 3) when the image holds at most
//      256 colours, grey (type 0) or grey-and-alpha (type 4) when every pixel
//      is grey, RGB (type 2) when every pixel is opaque; and a tRNS key
//      (types 0/2) when exactly one transparent value exists and every other
//      pixel is opaque, so the alpha channel can go entirely.
//   2. Filter choice per row — each row gets the filter (None, Sub, Up,
//      Average, Paeth) that a real deflate of the row, after the 32 KiB
//      written before it, says is cheapest. A minimum-sum screen picks the
//      best representation first, so the expensive search runs once.
//   3. Deflate — the winning filtered data is deflated at level 9, and the
//      smaller of the default and filtered strategies is kept.
//
// Only Node's built-ins are used. The whole program is this one file.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync, inflateSync } from 'node:zlib';

// ---------------------------------------------------------------------------
// PNG writing: signature, CRC-32, chunks.
// ---------------------------------------------------------------------------

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);

const CRC_TABLE = (() => {
  const table = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c;
  }
  return table;
})();

function crc32(bytes: Uint8Array, start = 0, end = bytes.length): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

const ascii = (s: string): Uint8Array => Uint8Array.from(s, (ch) => ch.charCodeAt(0));

type Chunk = [string, Uint8Array];

function pngOf(chunks: Chunk[]): Uint8Array {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width: number, height: number, colourType: number): Uint8Array {
  const data = new Uint8Array(13);
  const view = new DataView(data.buffer);
  view.setUint32(0, width);
  view.setUint32(4, height);
  data[8] = 8;
  data[9] = colourType;
  return data;
}

// ---------------------------------------------------------------------------
// PNG reading: the contest's own input is a stored colour-type-6 PNG, but the
// decoder below accepts every colour type the checker reads, so a re-run over
// an answer still decodes.
// ---------------------------------------------------------------------------

const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

interface Decoded {
  width: number;
  height: number;
  rgba: Uint8Array;
}

function decodePng(bytes: Uint8Array): Decoded {
  if (bytes.length < 8 || !SIGNATURE.every((b, i) => bytes[i] === b)) {
    throw new Error('not a PNG');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let width = 0;
  let height = 0;
  let colourType = 6;
  let palette: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idat: Uint8Array[] = [];
  while (at < bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      width = dv.getUint32(0);
      height = dv.getUint32(4);
      if (data[8] !== 8 || data[12] !== 0) throw new Error('unsupported PNG');
      colourType = data[9];
    } else if (type === 'PLTE') {
      palette = data;
    } else if (type === 'tRNS') {
      trns = data;
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const raw = inflateSync(Buffer.concat(idat.map((d) => Buffer.from(d))));
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) {
      samples.set(raw.subarray(src, src + stride), o);
    } else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) {
    rgba.set(samples);
  } else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = (palette as Uint8Array).length / 3;
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      rgba[d] = (palette as Uint8Array)[e * 3];
      rgba[d + 1] = (palette as Uint8Array)[e * 3 + 1];
      rgba[d + 2] = (palette as Uint8Array)[e * 3 + 2];
      rgba[d + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
  }
  return { width, height, rgba };
}

// ---------------------------------------------------------------------------
// Filters: the five PNG row filters and the minimum-sum cost of a filtered row.
// ---------------------------------------------------------------------------

function filterRow(type: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
  } else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

/** Sum of a filtered row's bytes read as signed values, absolute. */
function signedSum(row: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

/**
 * Filter choice per row: a fixed filter (0-4), 'minsum' (each row the filter
 * whose filtered bytes have the least signed sum), 'pairs' (each row the
 * filter with the fewest distinct neighbouring byte pairs), or 'brute' (each
 * row the filter whose deflate, with the 32 KiB written before it as the
 * dictionary, is smallest). The filter byte leads each row.
 */
function filtered(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  choice: number | 'minsum' | 'pairs' | 'brute',
): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride + 1));
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      trial[t][0] = t;
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost: number;
      if (choice === 'minsum') {
        cost = signedSum(trial[t].subarray(1));
      } else if (choice === 'pairs') {
        stamp += 1;
        let n = 0;
        const row = trial[t].subarray(1);
        for (let i = 1; i < row.length; i++) {
          const pair = (row[i - 1] << 8) | row[i];
          if (seen[pair] !== stamp) {
            seen[pair] = stamp;
            n += 1;
          }
        }
        cost = n;
      } else {
        const before = raw.subarray(Math.max(0, at - 32768), at);
        cost = deflateSync(
          trial[t],
          before.length === 0
            ? { level: 4, memLevel: 9 }
            : { level: 4, memLevel: 9, dictionary: before },
        ).length;
      }
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

// ---------------------------------------------------------------------------
// Analysis: what the image holds, so the smallest colour type can be chosen.
// ---------------------------------------------------------------------------

interface Colour {
  r: number;
  g: number;
  b: number;
  a: number;
  count: number;
}

interface Analysis {
  opaque: boolean;
  grey: boolean;
  colours: Colour[] | null;
  /** The one fully transparent RGB value, when every other pixel is opaque. */
  transparentKey: Colour | null;
}

function analyse(rgba: Uint8Array): Analysis {
  const n = rgba.length >>> 2;
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  let opaque = true;
  let grey = true;
  const counts = new Map<number, number>();
  let many = false;
  let transparentKey: Colour | null = null;
  const transparentSeen = new Map<number, number>();
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const a = rgba[d + 3];
    if (a !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (a === 0) {
      const rgb = (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
      transparentSeen.set(rgb, (transparentSeen.get(rgb) ?? 0) + 1);
    }
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else {
        counts.set(c, k + 1);
      }
    }
  }
  let colours: Colour[] | null = null;
  if (!many) {
    colours = [...counts.entries()].map(([word, count]) => {
      const b = new Uint8Array(Uint32Array.of(word).buffer);
      return { r: b[0], g: b[1], b: b[2], a: b[3], count };
    });
  }
  // A tRNS key works when there is exactly one transparent RGB value and
  // every pixel that is not fully transparent is fully opaque.
  if (transparentSeen.size === 1) {
    let partial = false;
    for (let d = 3; d < rgba.length; d += 4) {
      if (rgba[d] !== 0 && rgba[d] !== 255) {
        partial = true;
        break;
      }
    }
    if (!partial) {
      const [[rgb]] = [...transparentSeen.entries()];
      transparentKey = { r: (rgb >> 16) & 0xff, g: (rgb >> 8) & 0xff, b: rgb & 0xff, a: 0, count: 0 };
    }
  }
  return { opaque, grey, colours, transparentKey };
}

// ---------------------------------------------------------------------------
// Representations: the same pixels in fewer bytes per pixel.
// ---------------------------------------------------------------------------

interface Representation {
  samples: Uint8Array;
  bpp: number;
  colourType: number;
  /** Extra chunks (PLTE, tRNS) the representation needs, without IHDR/IDAT/IEND. */
  extra: Chunk[];
  /** Overhead bytes of the extra chunks as written (12 bytes per chunk). */
  extraBytes: number;
}

function luminance(c: Colour): number {
  return 0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
}

/** Palette orderings: transparent entries first (so tRNS stays short), then by count, or by luminance. */
function paletteOrder(colours: Colour[], by: 'count' | 'luminance'): Colour[] {
  const transparent = colours.filter((c) => c.a < 255);
  const opaque = colours.filter((c) => c.a === 255);
  const sort = (list: Colour[]): Colour[] =>
    [...list].sort((x, y) => (by === 'count' ? y.count - x.count : luminance(x) - luminance(y)));
  return [...sort(transparent), ...sort(opaque)];
}

function paletteRep(rgba: Uint8Array, width: number, height: number, colours: Colour[], by: 'count' | 'luminance'): Representation {
  const ordered = paletteOrder(colours, by);
  const indexOf = new Map<number, number>();
  ordered.forEach((c, i) => indexOf.set((c.r | (c.g << 8) | (c.b << 16) | (c.a << 24)) >>> 0, i));
  const n = width * height;
  const samples = new Uint8Array(n);
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  for (let i = 0; i < n; i++) samples[i] = indexOf.get(u32[i]) as number;
  const plte = new Uint8Array(ordered.length * 3);
  const trns: number[] = [];
  ordered.forEach((c, i) => {
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a < 255) trns.push(c.a);
  });
  const extra: Chunk[] = [['PLTE', plte]];
  // tRNS holds one alpha per palette entry up to the last transparent one;
  // transparent entries are first, so it is short.
  let lastTransparent = -1;
  ordered.forEach((c, i) => {
    if (c.a < 255) lastTransparent = i;
  });
  if (lastTransparent >= 0) extra.push(['tRNS', Uint8Array.from(trns.slice(0, lastTransparent + 1))]);
  const extraBytes = extra.reduce((s, [, d]) => s + 12 + d.length, 0);
  return { samples, bpp: 1, colourType: 3, extra, extraBytes };
}

function greyRep(rgba: Uint8Array, width: number, height: number, transparentKey: Colour | null): Representation {
  const n = width * height;
  const samples = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) samples[i] = rgba[d];
  if (transparentKey !== null) {
    // One grey value is transparent, every other pixel opaque: type 0 + tRNS.
    const trns = new Uint8Array([0, transparentKey.r]);
    return { samples, bpp: 1, colourType: 0, extra: [['tRNS', trns]], extraBytes: 14 };
  }
  let hasAlpha = false;
  for (let d = 3; d < rgba.length; d += 4) {
    if (rgba[d] !== 255) {
      hasAlpha = true;
      break;
    }
  }
  if (!hasAlpha) return { samples, bpp: 1, colourType: 0, extra: [], extraBytes: 0 };
  const samples2 = new Uint8Array(n * 2);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += 2) {
    samples2[s] = rgba[d];
    samples2[s + 1] = rgba[d + 3];
  }
  return { samples: samples2, bpp: 2, colourType: 4, extra: [], extraBytes: 0 };
}

function rgbRep(rgba: Uint8Array, width: number, height: number, transparentKey: Colour | null): Representation {
  const n = width * height;
  const samples = new Uint8Array(n * 3);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += 3) {
    samples[s] = rgba[d];
    samples[s + 1] = rgba[d + 1];
    samples[s + 2] = rgba[d + 2];
  }
  if (transparentKey !== null) {
    const trns = new Uint8Array([
      0, transparentKey.r,
      0, transparentKey.g,
      0, transparentKey.b,
    ]);
    return { samples, bpp: 3, colourType: 2, extra: [['tRNS', trns]], extraBytes: 18 };
  }
  return { samples, bpp: 3, colourType: 2, extra: [], extraBytes: 0 };
}

function rgbaRep(rgba: Uint8Array): Representation {
  return { samples: rgba, bpp: 4, colourType: 6, extra: [], extraBytes: 0 };
}

interface Form {
  samples: Uint8Array;
  bpp: number;
  colourType: number;
  extra: Chunk[];
  extraBytes: number;
  choices: (number | 'minsum' | 'pairs' | 'brute')[];
}

function formsOf(rgba: Uint8Array, width: number, height: number, info: Analysis): Form[] {
  const forms: Form[] = [];
  if (info.colours !== null) {
    // A palette holds the image in a third of the bytes of RGB or less, so
    // its RGB or RGBA form is not tried — but a grey image is tried as grey
    // too, because its samples are the grey values themselves.
    const byCount = paletteRep(rgba, width, height, info.colours, 'count');
    forms.push({ ...byCount, choices: [0] });
    const byLuminance = paletteRep(rgba, width, height, info.colours, 'luminance');
    forms.push({ ...byLuminance, choices: [0, 'minsum', 'brute'] });
    if (!info.grey) return forms;
  }
  const key = info.transparentKey;
  let rep: Representation;
  if (info.grey) {
    rep = greyRep(rgba, width, height, key);
  } else if (info.opaque) {
    rep = rgbRep(rgba, width, height, null);
  } else if (key !== null) {
    rep = rgbRep(rgba, width, height, key);
  } else {
    rep = rgbaRep(rgba);
  }
  forms.push({ ...rep, choices: [0, 1, 2, 3, 4, 'minsum', 'pairs', 'brute'] });
  return forms;
}

// ---------------------------------------------------------------------------
// Deflate: the smallest of a few level-9 runs of the winning filtered data.
// ---------------------------------------------------------------------------

function deflateBest(raw: Uint8Array): Buffer {
  const tries = [
    { level: 9, strategy: constants.Z_DEFAULT_STRATEGY },
    { level: 9, strategy: constants.Z_FILTERED },
    { level: 9, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY },
    { level: 9, memLevel: 9, strategy: constants.Z_FILTERED },
  ];
  let best: Buffer | null = null;
  for (const options of tries) {
    const out = deflateSync(raw, options);
    if (best === null || out.length < best.length) best = out;
  }
  return best as Buffer;
}

// ---------------------------------------------------------------------------
// One image: analyse, screen representations at level 6, brute-force the
// winner's filters, deflate at level 9, write the PNG.
// ---------------------------------------------------------------------------

function squeezeImage(rgba: Uint8Array, width: number, height: number, id = ''): Uint8Array {
  const info = analyse(rgba);
  const debug = process.env.PNG_DEBUG === '1';
  if (debug) {
    console.error(
      `${id}: colours=${info.colours === null ? '>256' : info.colours.length} grey=${info.grey} opaque=${info.opaque} trnsKey=${info.transparentKey !== null}`,
    );
  }
  // Screen every form with every filter choice at level 6, the way the
  // contest's own scale compressor does — a fixed filter can beat a clever
  // per-row choice when the image holds long runs of identical bytes.
  let bestForm: Form | null = null;
  let bestData: Uint8Array | null = null;
  let bestBytes = Infinity;
  for (const form of formsOf(rgba, width, height, info)) {
    for (const choice of form.choices) {
      const data = filtered(form.samples, width, height, form.bpp, choice);
      const bytes = deflateSync(data, { level: 6 }).length + form.extraBytes + 49;
      if (debug) console.error(`  type=${form.colourType} choice=${choice} L6=${bytes}`);
      if (bytes < bestBytes) {
        bestBytes = bytes;
        bestForm = form;
        bestData = data;
      }
    }
  }
  const form = bestForm as Form;
  const compressed = deflateBest(bestData as Uint8Array);
  if (debug) console.error(`  winner type=${form.colourType} final=${compressed.length + form.extraBytes + 49}`);
  const chunks: Chunk[] = [['IHDR', ihdrOf(width, height, form.colourType)], ...form.extra];
  chunks.push(['IDAT', new Uint8Array(compressed)]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// ---------------------------------------------------------------------------
// The run: every instance under the input dir, answers under the output dir.
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const decoded = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), squeezeImage(decoded.rgba, decoded.width, decoded.height, id));
}
