/**
 * Acme Fan Size & Coverage Guide.
 * Source of truth: Fan_Size_Chart_Website.pdf
 *
 * This is a port of `recommended_sweep()` in bot.py, for use on the Shopify
 * theme (a size calculator on the product or "How to Choose a Fan" page).
 * FanIQ itself does NOT call this -- the bot is Python and uses its own copy.
 * If the chart changes, change both, or the site and the bot will disagree.
 *
 * Note which column drives the answer: ROOM SIZE, not COVERAGE AREA. Coverage
 * is what a fan of that sweep actually reaches and is deliberately smaller;
 * sizing off it would undersize every room.
 */

/** @typedef {{maxSqFt:number,minIn:number,maxIn:number,coverage:string,label:string}} SizeRow */

/** @type {SizeRow[]} */
export const FAN_SIZE_CHART = [
  { maxSqFt: 90,        minIn: 20, maxIn: 32,  coverage: '30-70 sq ft',   label: 'compact and niche spaces' },
  { maxSqFt: 140,       minIn: 32, maxIn: 42,  coverage: '70-110 sq ft',  label: 'small rooms and utility areas' },
  { maxSqFt: 200,       minIn: 42, maxIn: 52,  coverage: '110-160 sq ft', label: 'medium rooms and living spaces' },
  { maxSqFt: 280,       minIn: 52, maxIn: 72,  coverage: '160-220 sq ft', label: 'large rooms and open-plan areas' },
  { maxSqFt: Infinity,  minIn: 72, maxIn: 100, coverage: '220+ sq ft',    label: 'expansive and double-height spaces' },
];

/** Above this the guide calls for a 72-100" fan, or two fans working together. */
export const MULTI_FAN_SQ_FT = 280;

const MM_PER_INCH = 25.4;

/**
 * Map a room area to the sweep the guide recommends.
 *
 * @param {number} roomSqFt  Room area in square feet.
 * @returns {{minIn:number,maxIn:number,minMm:number,maxMm:number,
 *            coverage:string,label:string,multiFan:boolean,belowChart:boolean}}
 * @throws {TypeError} if roomSqFt is not a positive finite number.
 */
export function getRecommendedFanSweep(roomSqFt) {
  const area = Number(roomSqFt);
  if (!Number.isFinite(area) || area <= 0) {
    throw new TypeError(`roomSqFt must be a positive number, received ${roomSqFt}`);
  }

  const row = FAN_SIZE_CHART.find(r => area <= r.maxSqFt);
  return {
    minIn: row.minIn,
    maxIn: row.maxIn,
    minMm: Math.round(row.minIn * MM_PER_INCH),
    maxMm: Math.round(row.maxIn * MM_PER_INCH),
    coverage: row.coverage,
    label: row.label,
    multiFan: area > MULTI_FAN_SQ_FT,
    // The chart starts at 40 sq ft. Smaller still gets the smallest fan, but
    // say so rather than implying the guide covers it.
    belowChart: area < 40,
  };
}

/**
 * The reverse lookup: what a fan of this sweep actually reaches.
 *
 * The chart carries two different areas and they answer different questions.
 * ROOM SIZE answers "what fan for my room"; COVERAGE AREA answers "how much
 * does this fan cover", and is smaller. Reading the wrong column oversells the
 * fan by a whole bracket -- a 52" fan suits a 200 sq ft room but directly
 * covers 110-160.
 *
 * A sweep on a boundary belongs to the LOWER band: 52" is the top of 42-52,
 * not the bottom of 52-72.
 *
 * @param {number} sweepInches
 * @returns {{minIn:number,maxIn:number,coverage:string,roomMax:number,label:string}}
 */
export function getCoverageForSweep(sweepInches) {
  const sweep = Number(sweepInches);
  if (!Number.isFinite(sweep) || sweep <= 0) {
    throw new TypeError(`sweepInches must be a positive number, received ${sweepInches}`);
  }
  const row = FAN_SIZE_CHART.find(r => sweep <= r.maxIn) ?? FAN_SIZE_CHART[FAN_SIZE_CHART.length - 1];
  return {
    minIn: row.minIn, maxIn: row.maxIn,
    coverage: row.coverage, roomMax: row.maxSqFt, label: row.label,
  };
}

/**
 * Square footage from dimensions, so "10x12" and "15 by 15" both work.
 *
 * @param {string} text
 * @returns {number|null} Area in sq ft, or null if no dimensions were found.
 */
export function parseRoomArea(text) {
  // Phone keyboards produce the multiplication sign and curly quotes, which
  // mean exactly what their ASCII twins mean. "15\u00d715" was falling through
  // and losing the sizing answer. Keep this in step with _normalise_symbols()
  // in bot.py.
  const s = String(text || '')
    .replace(/[\u00d7\u2715\u2716\u2573\u2a2f]/g, 'x')
    .replace(/[\u2018\u2019\u2032]/g, "'")
    .toLowerCase();

  // "10x12", "15 by 15", "12 X 14 ft", "10' x 12'" -- but not "{{7*7}}", so no "*"
  const dims = s.match(/(?<![\d,.])(\d{1,3})\s*(?:feet|foot|ft|')?\s*(?:x|by)\s*(\d{1,3})(?![\d,.])/);
  if (dims) return Number(dims[1]) * Number(dims[2]);

  // "150 sq ft", "1,200 square feet"
  const area = s.match(/(?<![\d,.])(\d[\d,]*)(?![\d,])\s*(?:sq\.?\s*(?:ft|feet)|square\s*(?:feet|foot))/);
  if (area) return Number(area[1].replace(/,/g, ''));

  return null;
}

/**
 * The sentence to show, in the guide's own wording.
 *
 * @param {number} roomSqFt
 * @returns {string}
 */
export function describeRecommendedSweep(roomSqFt) {
  const b = getRecommendedFanSweep(roomSqFt);
  const size = Number(roomSqFt);

  if (b.multiFan) {
    if (size > MULTI_FAN_SQ_FT * 3) {
      const n = Math.max(3, Math.round(size / 250));
      return `At ${size} sq ft no single fan will cover the space. The guide's `
           + `largest bracket is a ${b.minIn}-${b.maxIn} inch sweep; for an area `
           + `this size plan on roughly ${n} of them spaced evenly.`;
    }
    return `At ${size} sq ft you are into the largest bracket -- the guide calls `
         + `for a ${b.minIn}-${b.maxIn} inch sweep, or two fans mounted apart for `
         + `even coverage.`;
  }
  if (b.belowChart) {
    return `${size} sq ft is below the chart, which starts at 40 sq ft. A `
         + `${b.minIn}-${b.maxIn} inch fan is the smallest we make and will more `
         + `than cover it.`;
  }
  return `For about ${size} sq ft, Acme's size guide puts you in the `
       + `${b.minIn}-${b.maxIn} inch sweep band (${b.label}).`;
}

/**
 * Placement, in Acme's approved wording. Kept verbatim so the bot, the size
 * guide PDF and the website all say the same thing. Deliberately not "centre
 * the fan": a centred fan concentrates airflow where nobody is sitting.
 */
export const PLACEMENT_ADVICE =
  'For optimal comfort, position the fan directly over key activity zones\u2014'
  + 'like your bed, dining table, or sofa\u2014rather than strictly centering it '
  + 'in the room, as central mounting concentrates airflow in the middle.';
