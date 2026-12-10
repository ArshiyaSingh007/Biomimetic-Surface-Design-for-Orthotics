// Biomimetic Surface Design for Orthotics: deck in the style of the Group 26 review deck.
const pptxgen = require('pptxgenjs');
const { applyTheme } = require('/root/.claude/skills/synced/0e796c5c-5c3b-42db-a06b-3e9423a96af3_97d2a927-f095-49ed-a493-49612168a4f4/pptx/scripts/apply_theme.js');

const THEME = {
  name: 'Group26 Review', headFontFace: 'Calibri', bodyFontFace: 'Calibri',
  colors: { dk1: '1B1B1B', lt1: 'FFFFFF', dk2: '2A528B', lt2: 'E1E6EC', accent1: '2A528B', accent2: 'A8790E',
            accent3: 'E8871E', accent4: 'F1EBD8', accent5: '595959', accent6: 'F2F4F7', hlink: '2A528B', folHlink: '595959' },
};
const HEX = { navy: '2A528B', gold: 'A8790E', orange: 'E8871E', beige: 'F1EBD8', grey: '595959', pale: 'F2F4F7', blue: 'E1E6EC', ink: '1B1B1B', line: 'D9D9D9', mid: '9AA3AE' };
const IMG = '/home/claude/deck/img/';
const W = 13.333, M = 0.45;

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE';
pres.title = 'Biomimetic Surface Design for Orthotics';
pres.author = 'Arshiya Singh';
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layouts ----------
const rule = () => [
  { line: { x: M, y: 1.02, w: 2.6, h: 0, line: { color: '7F7F7F', width: 1 } } },
  { line: { x: M + 2.6, y: 1.02, w: W - 2 * M - 2.6, h: 0, line: { color: 'BFBFBF', width: 0.75 } } },
];
const slideNum = { x: W - 0.9, y: 7.08, w: 0.5, h: 0.28, fontSize: 10, color: '1B1B1B', align: 'right' };
pres.defineSlideMaster({ title: 'TITLE', background: { color: 'FFFFFF' } });
pres.defineSlideMaster({
  title: 'CENTER', background: { color: 'FFFFFF' }, slideNumber: slideNum,
  objects: [...rule(), { placeholder: { options: { name: 'title', type: 'title', x: M, y: 0.22, w: W - 2 * M, h: 0.72, align: 'center', valign: 'middle', fontSize: 32, bold: true, color: C.text1, margin: 0 }, text: '' } }],
});
pres.defineSlideMaster({
  title: 'STAGE', background: { color: 'FFFFFF' }, slideNumber: slideNum,
  objects: [...rule(), { placeholder: { options: { name: 'title', type: 'title', x: M, y: 0.22, w: 7.85, h: 0.72, align: 'left', valign: 'middle', fontSize: 32, bold: true, color: C.text1, margin: 0 }, text: '' } }],
});

// ---------- helpers ----------
const T = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, margin: 0.04, valign: 'top', fontSize: 14, color: C.text1 }, o));
function takeaway(s, text, y = 6.42, x = M, w = W - 2 * M, h = 0.55) {
  s.addText(text, { shape: pres.shapes.ROUNDED_RECTANGLE, x, y, w, h, rectRadius: 0.06, fill: { color: C.accent1 }, line: { color: C.accent1 },
    color: C.background1, bold: true, fontSize: 15, align: 'left', valign: 'middle', margin: 10, objectName: 'takeaway' });
}
function box(s, x, y, w, h, fill, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.05, fill: { color: fill }, line: { color: fill }, objectName: name || 'card' });
}
function outlineBox(s, x, y, w, h, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.05, fill: { color: C.background1 }, line: { color: HEX.line, width: 0.75 }, objectName: name || 'outline' });
}
function chevrons(s, items, x, y, w, h, opts = {}) {
  const gap = 0.06, n = items.length, cw = (w - gap * (n - 1)) / n;
  items.forEach((it, i) => {
    const fill = opts.fills ? opts.fills[i] : C.accent1;
    s.addText(it, { shape: i === 0 ? pres.shapes.PENTAGON : pres.shapes.CHEVRON, x: x + i * (cw + gap), y, w: cw, h,
      fill: { color: fill }, line: { color: fill }, color: C.background1, bold: true, fontSize: opts.fontSize || 14,
      align: 'center', valign: 'middle', margin: 3, objectName: `step ${i + 1}` });
  });
  return cw + gap;
}
function pills(s, active) {
  ['Stage 0', 'Stage 1', 'Stage 2', 'Stage 3', 'Stage 4'].forEach((t, i) => {
    const on = active.includes(i);
    s.addText(t, { shape: pres.shapes.ROUNDED_RECTANGLE, x: 8.42 + i * 0.9, y: 0.42, w: 0.84, h: 0.36, rectRadius: 0.18,
      fill: { color: on ? C.accent1 : C.background1 }, line: { color: on ? C.accent1 : C.text1, width: 0.75 },
      color: on ? C.background1 : C.text1, bold: on, fontSize: 11, align: 'center', valign: 'middle', margin: 0, objectName: `pill ${t}` });
  });
}
function stat(s, x, y, w, big, label, bigSize = 28) {
  T(s, big, { x, y, w, h: 0.55, fontSize: bigSize, bold: true, color: C.accent2, valign: 'bottom' });
  T(s, label, { x, y: y + 0.56, w, h: 0.55, fontSize: 12, color: C.text1 });
}
const tblHead = (arr) => arr.map((t) => ({ text: t, options: { bold: true, color: 'FFFFFF', fill: { color: HEX.navy }, fontSize: 12.5, valign: 'middle' } }));

// =====================================================================
// 1. Title
// =====================================================================
pres.addSection({ title: 'Introduction' });
let s = pres.addSlide({ masterName: 'TITLE', sectionTitle: 'Introduction' });
s.addText('TOE SEPARATOR REDESIGN', { shape: pres.shapes.RECTANGLE, x: 0, y: 0, w: W, h: 0.42, fill: { color: C.accent1 }, line: { color: C.accent1 },
  color: C.background1, bold: true, fontSize: 12, charSpacing: 3, align: 'center', valign: 'middle', margin: 0, objectName: 'top band' });
s.addText('Biomimetic Surface Design for Orthotics', { x: M, y: 0.75, w: W - 2 * M, h: 0.9, isTextBox: true, fontSize: 40, bold: true, align: 'center', valign: 'middle', color: C.text1, margin: 0 });
s.addText('Nature-inspired textures for a silicone toe separator, tested with physics-informed neural networks (PINNs)',
  { x: M, y: 1.62, w: W - 2 * M, h: 0.5, isTextBox: true, fontSize: 18, align: 'center', color: C.text1, margin: 0 });
const sq = W / 5, sy = 2.45, sh = 2.67;
['snake', 'cactus', null, 'hex', 'beetle'].forEach((t, i) => {
  if (t) s.addImage({ path: IMG + `tile_${t}.png`, x: i * sq, y: sy, w: sq, h: sh, altText: `${t} texture pattern` });
});
s.addImage({ path: IMG + 'separator_clean.png', x: 2 * sq + (sq - 2.35) / 2, y: sy + 0.08, w: 2.35, h: 2.35 / 0.91, altText: 'Plain silicone toe separator (CAD render)' });
T(s, 'Snake scales', { x: 0, y: sy + sh + 0.05, w: sq, h: 0.3, fontSize: 11, align: 'center', color: C.text1 });
T(s, 'Cactus slots', { x: sq, y: sy + sh + 0.05, w: sq, h: 0.3, fontSize: 11, align: 'center', color: C.text1 });
T(s, 'Plain separator', { x: 2 * sq, y: sy + sh + 0.05, w: sq, h: 0.3, fontSize: 11, align: 'center', color: C.text1 });
T(s, 'Tree-frog pillars', { x: 3 * sq, y: sy + sh + 0.05, w: sq, h: 0.3, fontSize: 11, align: 'center', color: C.text1 });
T(s, 'Beetle bumps', { x: 4 * sq, y: sy + sh + 0.05, w: sq, h: 0.3, fontSize: 11, align: 'center', color: C.text1 });
T(s, [{ text: 'Arshiya Singh', options: { breakLine: true } }, { text: 'ME23B159', options: {} }],
  { x: M, y: 5.95, w: W - 2 * M, h: 0.75, fontSize: 17, align: 'center', valign: 'middle', color: C.text1 });
s.addNotes('Toe separators are simple silicone parts, but patients give them up because of pain and sweat. This project asks whether a nature-inspired surface texture can manage sweat, and uses physics-informed neural networks to test the ideas before making anything.');

// =====================================================================
// 2. Problem statement
// =====================================================================
s = pres.addSlide({ masterName: 'CENTER', sectionTitle: 'Introduction' });
s.addText('The Problem: Sweat Trapped Against the Skin', { placeholder: 'title' });
s.addImage({ path: IMG + 'separator_clean.png', x: 0.75, y: 1.3, w: 2.2, h: 2.2 / 0.91, altText: 'Silicone toe separator' });
T(s, [
  { text: 'A silicone toe separator', options: { bold: true, breakLine: true } },
  { text: 'sits between two toes to hold them apart (e.g. for bunions or overlapping toes). It is worn for hours inside a shoe, pressed against the skin of both toes.', options: {} },
], { x: 3.15, y: 1.3, w: 3.6, h: 1.4, fontSize: 14 });
T(s, [
  { text: 'Plain silicone does not let sweat through. ', options: { bold: true } },
  { text: 'Sweat can only escape at the edges of the contact, so the skin stays wet and soft while it is rubbed.', options: {} },
], { x: 3.15, y: 2.72, w: 3.6, h: 1.05, fontSize: 14 });
// clinical evidence
outlineBox(s, 7.15, 1.3, 5.73, 2.3, 'evidence card');
T(s, 'What patients report (Illgner et al. 2014, 44 patients, 18 months)', { x: 7.35, y: 1.38, w: 5.4, h: 0.35, fontSize: 13, bold: true, color: C.accent1 });
stat(s, 7.35, 1.8, 2.6, '19 of 44', 'had stopped wearing their silicone toe orthoses', 34);
stat(s, 10.15, 1.8, 2.6, '#2 reason', 'for stopping was sweat problems, after pain', 34);
T(s, 'Skin tears and fungal infection (tinea) were also reported.', { x: 7.35, y: 3.12, w: 5.4, h: 0.35, fontSize: 12, color: C.text1 });
// gaps
box(s, M, 3.95, 6.1, 0.9, C.accent6, 'gap 1');
T(s, [{ text: 'Gap 1 · Sweat has nowhere to go', options: { bold: true, breakLine: true } },
  { text: 'A thin gap under the separator floods in about a minute of active sweating.', options: {} }], { x: M + 0.15, y: 4.02, w: 5.8, h: 0.8, fontSize: 13.5 });
box(s, 6.78, 3.95, 6.1, 0.9, C.accent6, 'gap 2');
T(s, [{ text: 'Gap 2 · Less friction is not the fix', options: { bold: true, breakLine: true } },
  { text: 'The separator must grip to stay in place, so the goal is a drier contact, not a slippery one.', options: {} }], { x: 6.93, y: 4.02, w: 5.8, h: 0.8, fontSize: 13.5 });
s.addText([{ text: 'PROBLEM STATEMENT', options: { bold: true, fontSize: 14, breakLine: true } },
  { text: 'Can a nature-inspired surface texture move sweat out of the skin–separator contact, without losing the grip that keeps the separator in place?', options: { fontSize: 15 } }],
  { shape: pres.shapes.ROUNDED_RECTANGLE, x: M, y: 5.1, w: W - 2 * M, h: 1.2, rectRadius: 0.06, fill: { color: C.accent1 }, line: { color: C.accent1 },
    color: C.background1, valign: 'middle', margin: 12, objectName: 'problem statement' });
s.addNotes('Illgner et al. followed 44 patients with interdigital silicone orthoses: by 18 months 19 had stopped using them, with pain the top reason and sweat the second. The flooding estimate uses published sweat rates over our contact patch.');

// =====================================================================
// 3. Why these textures
// =====================================================================
pres.addSection({ title: 'Design ideas' });
s = pres.addSlide({ masterName: 'CENTER', sectionTitle: 'Design ideas' });
s.addText('Why These Textures?', { placeholder: 'title' });
const cards = [
  ['cactus', 'Cactus slots', 'WINNER', 'Cactus spines pull water droplets one way along tapered grooves.', 'Slots that steer sweat out to the edge.', '✓ Sweat film −55%, grip kept, mildest pressure rise.', 'win'],
  ['hybrid', 'Absorbent channels', 'RUNNER-UP', 'Frog-pad channels filled with an absorbent, as in wound dressings.', 'Channels that soak sweat up.', '✓ Sweat −49%, but it relies on an assumed absorbent; durability unknown.', 'run'],
  ['hex', 'Tree-frog pillars', 'LIMITATION', 'Frog toe pads drain water through channels to grip wet leaves.', 'Drain sweat between pillars.', '✗ Built for grip; pressure peaks 9× flat at pillar edges.', 'lim'],
  ['lattice', 'Open lattice', 'LIMITATION', 'Open cellular structures (bone, honeycomb, printed insoles).', 'Open cells that store and vent sweat.', '✗ 0.2 mm struts collapse under toe load; pressure peaks 4.7×.', 'lim'],
  ['snake', 'Snake scales', 'LIMITATION', 'Belly scales slide easily forwards and grip backwards.', 'Easy sliding in one direction.', '✗ On soft silicone the one-way effect fell to ~9% (vs ~33% on hard plastic).', 'lim'],
  ['beetle', 'Namib beetle bumps', 'LIMITATION', 'Bumps on the beetle\'s back collect fog water.', 'Gather sweat and let it run off.', '✗ Built to collect water, the opposite of our goal; skin stress 13–37× flat.', 'lim'],
];
const cw3 = (W - 2 * M - 0.5) / 3, ch3 = 2.42;
cards.forEach((c, k) => {
  const x = M + (k % 3) * (cw3 + 0.25), y = 1.25 + Math.floor(k / 3) * (ch3 + 0.2);
  box(s, x, y, cw3, ch3, c[6] === 'lim' ? C.accent6 : C.accent4, c[1]);
  s.addImage({ path: IMG + `render_${c[0] === 'cactus' ? 'cactus_A' : c[0]}.png`, x: x + 0.1, y: y + 0.2, w: 1.05, h: 1.05 / (1291 / 1125), altText: `Toe separator with ${c[1].toLowerCase()}` });
  T(s, c[1], { x: x + 1.25, y: y + 0.14, w: cw3 - 1.35, h: 0.38, fontSize: 16, bold: true });
  const bfill = c[6] === 'win' ? C.accent1 : c[6] === 'run' ? C.accent2 : C.accent5;
  s.addText(c[2], { shape: pres.shapes.ROUNDED_RECTANGLE, x: x + 1.25, y: y + 0.6, w: 1.3, h: 0.3, rectRadius: 0.15, fill: { color: bfill }, line: { color: bfill },
    color: C.background1, bold: true, fontSize: 10.5, align: 'center', valign: 'middle', margin: 0, objectName: `${c[1]} badge` });
  T(s, [
    { text: 'Nature: ', options: { bold: true } }, { text: c[3], options: { breakLine: true } },
    { text: 'Idea: ', options: { bold: true } }, { text: c[4], options: { breakLine: true } },
    { text: c[5], options: { bold: true, color: c[6] === 'lim' ? C.accent5 : C.accent1 } },
  ], { x: x + 0.15, y: y + 1.17, w: cw3 - 0.3, h: ch3 - 1.22, fontSize: 12, paraSpaceAfter: 3 });
});
takeaway(s, 'Getting sweat out is a drainage problem: shapes that channel liquid away win; shapes built for grip or for collecting water do not.');
s.addNotes('All six ideas were simulated under the same toe load. Percentages are against a flat silicone control: sweat film from the moisture model, pressure as the 99th-percentile contact pressure. Snake and beetle were dropped after Stage 1; their numbers are against their own Stage 1 controls.');

// =====================================================================
// 4. Research
// =====================================================================
s = pres.addSlide({ masterName: 'CENTER', sectionTitle: 'Design ideas' });
s.addText('How We Found These Ideas, and Who Saw Similar Effects', { placeholder: 'title' });
const stepW = chevrons(s, ['Clinical complaint', 'Look to nature', 'Screen by mechanism', 'Simulate and compare'], M, 1.25, W - 2 * M, 0.55, { fontSize: 14 });
['Sweat and pain make patients stop', 'Surfaces that handle water', 'Moves liquid away? Or grips / collects?', 'Same toe load for every texture'].forEach((t, i) =>
  T(s, t, { x: M + i * stepW, y: 1.85, w: stepW - 0.06, h: 0.35, fontSize: 12, align: 'center', color: C.text1 }));
const R = (a, b, c, hl) => [a, b, c].map((t, i) => ({ text: t, options: { bold: i === 0, fill: { color: hl ? HEX.beige : (i === 0 ? HEX.pale : 'FFFFFF') }, valign: 'middle' } }));
s.addTable([
  tblHead(['Study (nature model)', 'What they found', 'What it means for us']),
  R('Ju et al. 2012, Nature Commun. (cactus)', 'Cone-shaped, grooved spines move droplets one way, driven by a pressure difference along the cone', 'Tapered slots can steer sweat to the edge: supports the cactus design', true),
  R('Gefen et al. 2026, Int. Wound J. (absorbent dressing)', 'An absorbent fibre contact layer had wet friction 0.19, against 1.47 for silicone', 'Soaking sweat up beats shaping silicone: the idea behind the hybrid', true),
  R('Federle et al. 2006, J. R. Soc. Interface (tree frog)', 'Hexagonal cells separated by channels keep toe pads gripping when wet', 'Designed for grip, not for letting go: explains the pillar result'),
  R('Baum et al. 2014, Beilstein J. Nanotechnol. (snake)', 'Snake-inspired epoxy: friction about 33% lower along the scales than against', 'Measured hard-on-hard; on soft silicone we saw only ~9%'),
  R('Parker & Lawrence 2001, Nature (Namib beetle)', 'Water-loving bumps on a water-repelling back collect fog', 'It collects water, the opposite of what a sweaty toe needs'),
  R('Zhang & Mak 1999, Prosthet. Orthot. Int. (skin)', 'Silicone had the highest skin friction of five materials tested: 0.61', 'The friction value (0.6) used in every model here'),
], { x: M, y: 2.4, w: W - 2 * M, colW: [3.35, 4.7, 4.38], fontSize: 13, border: { type: 'solid', pt: 0.5, color: HEX.line }, margin: [0.04, 0.08, 0.04, 0.08], rowH: [0.45, 0.66, 0.66, 0.66, 0.66, 0.66, 0.66] });
s.addNotes('Highlighted rows support the two designs we carry forward. Gefen et al. used a silicone skin substitute at low pressure, so only the dry-to-wet trend is carried over, not the absolute values.');

// =====================================================================
// 5. Why PINNs
// =====================================================================
pres.addSection({ title: 'Method' });
s = pres.addSlide({ masterName: 'CENTER', sectionTitle: 'Method' });
s.addText('Why PINNs, and Not Only Abaqus?', { placeholder: 'title' });
const P = (a, b, c) => [{ text: a, options: { bold: true, fill: { color: HEX.pale }, valign: 'middle' } },
  { text: b, options: { valign: 'middle' } }, { text: c, options: { valign: 'middle', fill: { color: HEX.blue } } }];
s.addTable([
  tblHead(['', 'Abaqus (finite elements)', 'PINN (our approach)']),
  P('Geometry', 'Needs a mesh; 0.3 mm slots need tiny elements. Our filleted CAD would not mesh.', 'No mesh. The shape is a formula; a new texture is a new formula.'),
  P('Cost', 'Commercial licence and a workstation', 'Free software (PyTorch) on 2 CPU cores'),
  P('Many designs', 'Rebuild and remesh every time', 'A trained model is the starting point for the next design'),
  P('One run', 'Faster: about 1.5 min (coarse mesh)', 'Slower: about 25 min per design'),
  P('Trust', 'Mature and well tested: the reference', 'Must be checked, so we matched it to Abaqus (Stage 3)'),
], { x: M, y: 1.3, w: 8.9, colW: [1.7, 3.6, 3.6], fontSize: 13, border: { type: 'solid', pt: 0.5, color: HEX.line }, margin: [0.05, 0.08, 0.05, 0.08], rowH: [0.45, 0.9, 0.9, 0.9, 0.9, 0.9] });
box(s, 9.65, 1.3, 3.23, 4.95, C.accent4, 'stats card');
stat(s, 9.85, 1.4, 2.9, 'No mesh', 'a texture is a formula, not a re-meshing job', 30);
stat(s, 9.85, 2.95, 2.9, '2 CPU cores', 'enough for every PINN run in this project', 30);
stat(s, 9.85, 4.5, 2.9, '8 designs', 'run on one set-up, with no remeshing', 30);
takeaway(s, 'PINNs make trying many textures cheap and flexible; Abaqus stays the yardstick that checks them.');
s.addNotes('Honest trade-off: a single coarse Abaqus run took about 96 seconds, a PINN run about 20 to 30 minutes. The PINN advantage is flexibility, not raw speed: no meshing, no licence, and the same set-up reused for every design. The sweat film is solved separately, on the deformed gap from the PINN.');

// =====================================================================
// 6. Methodology
// =====================================================================
s = pres.addSlide({ masterName: 'CENTER', sectionTitle: 'Method' });
s.addText('How a PINN Works', { placeholder: 'title' });
T(s, 'Abaqus', { x: M, y: 1.3, w: 1.3, h: 0.55, fontSize: 16, bold: true, valign: 'middle', color: C.text1 });
T(s, 'PINN', { x: M, y: 2.62, w: 1.3, h: 0.55, fontSize: 16, bold: true, valign: 'middle', color: C.accent1 });
const cx0 = 1.85, cwid = W - M - cx0;
const st1 = chevrons(s, ['Mesh the part', 'Equations per element', 'Solve all at once', 'Answer at nodes'], cx0, 1.3, cwid, 0.55, { fills: Array(4).fill('8A97A8'), fontSize: 13.5 });
['Split into thousands of small elements', 'Stiffness of every element', 'One giant system of equations', 'Movement at element corners'].forEach((t, i) =>
  T(s, t, { x: cx0 + i * st1, y: 1.9, w: st1 - 0.1, h: 0.4, fontSize: 12, align: 'center', color: C.text1 }));
const st2 = chevrons(s, ['Sample points', 'Network guesses', 'Physics scores it', 'Adjust and repeat'], cx0, 2.62, cwid, 0.55, { fontSize: 13.5 });
['Random points inside skin and silicone, new ones each round', 'A small neural network says how each point moves', 'Total energy of that guess (cards below)', 'Nudge the network to lower the score, ~5,000 times'].forEach((t, i) =>
  T(s, t, { x: cx0 + i * st2, y: 3.22, w: st2 - 0.1, h: 0.55, fontSize: 12, align: 'center', color: C.text1 }));
const sc = [['1', 'Stretch energy', 'How much skin and silicone are squashed or stretched. Silicone (1 MPa) is stiffer than skin (0.15 MPa).'],
  ['2', 'Overlap penalty', 'A steep cost if skin and silicone pass into each other. That cost is the contact pressure.'],
  ['3', 'Friction work', 'Sliding costs up to 0.6 × the contact pressure, so the skin sticks until pushed hard enough.']];
sc.forEach((c, i) => {
  const x = M + i * 2.98, y = 4.0, w = 2.83, h = 2.2;
  box(s, x, y, w, h, C.accent6, c[1]);
  s.addText(c[0], { shape: pres.shapes.OVAL, x: x + 0.15, y: y + 0.15, w: 0.42, h: 0.42, fill: { color: C.accent1 }, line: { color: C.accent1 }, color: C.background1, bold: true, fontSize: 14, align: 'center', valign: 'middle', margin: 0 });
  T(s, c[1], { x: x + 0.65, y: y + 0.15, w: w - 0.75, h: 0.42, fontSize: 15, bold: true, valign: 'middle' });
  T(s, c[2], { x: x + 0.15, y: y + 0.7, w: w - 0.3, h: h - 0.8, fontSize: 12.5 });
});
box(s, 9.45, 4.0, W - M - 9.45, 2.2, C.accent4, 'intuition');
T(s, [{ text: 'The intuition', options: { bold: true, color: C.accent2, breakLine: true } },
  { text: 'Squeeze a rubber part and it settles into the shape that stores the least energy. The PINN searches for that shape directly. The fixed base and the pushed skin face are built into its output, so they always hold. Sweat uses the same idea: it flows through open gaps and barely moves where skin is pressed flat.', options: {} }],
  { x: 9.6, y: 4.08, w: W - M - 9.75, h: 2.05, fontSize: 12.5 });
takeaway(s, 'Random points instead of a mesh is what makes a new texture cheap to try.');
s.addNotes('Deep-energy PINN: two networks (skin, silicone), each 4 layers of 48 neurons. Training minimises total potential energy plus a contact penalty and a regularised Coulomb friction term. The sweat film is solved on the contact patch with a flow resistance that depends on the local gap.');

// =====================================================================
// 6b. PINN workflow (same flowchart as the poster)
// =====================================================================
s = pres.addSlide({ masterName: 'CENTER', sectionTitle: 'Method' });
s.addText('PINN Workflow', { placeholder: 'title' });
{
  const by = 1.55, bh = 2.0, bw = 1.48, dw = 1.85, gap = (W - 2 * M - 6 * bw - dw) / 6;
  const steps = [
    ['Problem set-up', 'CAD geometry, Neo-Hookean materials, 1 mm compression and slide'],
    ['Point sampling', 'Random collocation points in skin and silicone'],
    ['Network prediction', 'Neural network outputs the displacement field'],
    ['Physics-based loss', 'Neo-Hookean strain energy + contact penalty + frictional work'],
    null,
    ['Post-processing', 'Contact pressure, forces and skin stress'],
    ['Sweat-film analysis', 'Thin-film sweat flow over the contact patch'],
  ];
  const xs = []; let x = M;
  steps.forEach((st, i) => {
    const w = st ? bw : dw; xs.push([x, w]);
    if (st) {
      const last = i === steps.length - 1;
      s.addText([{ text: st[0], options: { bold: true, fontSize: 13.5, breakLine: true } }, { text: st[1], options: { fontSize: 12, color: C.text1 } }],
        { shape: pres.shapes.ROUNDED_RECTANGLE, x, y: by, w, h: bh, rectRadius: 0.08, fill: { color: last ? C.accent4 : C.accent6 },
          line: { color: last ? C.accent2 : C.accent1, width: 1.25 }, color: C.text1, align: 'center', valign: 'middle', margin: 6, paraSpaceAfter: 4, objectName: st[0] });
    } else {
      s.addText([{ text: 'Loss', options: { breakLine: true } }, { text: 'minimised?', options: {} }], { shape: pres.shapes.DIAMOND, x, y: by + (bh - 1.75) / 2, w, h: 1.75, fill: { color: C.accent1 }, line: { color: C.accent1 },
        color: C.background1, bold: true, fontSize: 11.5, align: 'center', valign: 'middle', margin: 0, objectName: 'decision' });
    }
    x += w + gap;
  });
  const ay = by + bh / 2;
  for (let i = 0; i < steps.length - 1; i++) {
    const [x0, w0] = xs[i], [x1] = xs[i + 1];
    s.addShape(pres.shapes.LINE, { x: x0 + w0 + 0.03, y: ay, w: x1 - x0 - w0 - 0.06, h: 0, line: { color: C.accent1, width: 2, endArrowType: 'triangle' }, objectName: `arrow ${i + 1}` });
  }
  T(s, 'yes', { x: xs[4][0] + xs[4][1], y: ay - 0.34, w: gap, h: 0.3, fontSize: 12, bold: true, align: 'center', color: C.accent1 });
  // loop back: decision -> point sampling
  const dx = xs[4][0] + dw / 2, px = xs[1][0] + bw / 2, ly = by + bh + 0.42;
  s.addShape(pres.shapes.LINE, { x: dx, y: by + (bh + 1.75) / 2, w: 0, h: ly - (by + (bh + 1.75) / 2), line: { color: C.accent2, width: 2 }, objectName: 'loop down' });
  s.addShape(pres.shapes.LINE, { x: px, y: ly, w: dx - px, h: 0, line: { color: C.accent2, width: 2 }, objectName: 'loop across' });
  s.addShape(pres.shapes.LINE, { x: px, y: by + bh + 0.03, w: 0, h: ly - by - bh - 0.03, flipV: true, line: { color: C.accent2, width: 2, endArrowType: 'triangle' }, objectName: 'loop up' });
  T(s, 'no: update network weights (~5,000 iterations)', { x: px, y: ly + 0.05, w: dx - px, h: 0.32, fontSize: 12.5, bold: true, align: 'center', color: C.accent2 });
  const info = [
    ['What the network learns', 'The displacement of every point in skin and silicone. The fixed base and the applied squeeze are built into its output, so they always hold.'],
    ['How it trains', 'Adam optimiser, about 5,000 iterations, with fresh random points each iteration. About 25 min per design on 2 CPU cores.'],
    ['What comes out', 'Contact pressure map, normal and friction force and skin stress; the sweat-film model then runs on the contact patch.'],
  ];
  const iw = (W - 2 * M - 0.5) / 3;
  info.forEach((c, i) => {
    const ix = M + i * (iw + 0.25), iy = 4.75;
    box(s, ix, iy, iw, 1.35, i === 2 ? C.accent4 : C.accent6, c[0]);
    T(s, [{ text: c[0], options: { bold: true, color: i === 2 ? C.accent2 : C.accent1, breakLine: true } }, { text: c[1], options: {} }],
      { x: ix + 0.15, y: iy + 0.1, w: iw - 0.3, h: 1.15, fontSize: 13.5, paraSpaceAfter: 3 });
  });
}
takeaway(s, 'The same loop runs for every texture; only the geometry formula changes.');
s.addNotes('Two networks (skin and silicone), each 4 layers of 48 neurons. The loss is the total potential energy with a Neo-Hookean strain energy, plus a contact penalty that acts as the contact pressure, plus regularised Coulomb friction work (friction 0.6). Collocation points are resampled every iteration.');

// =====================================================================
// 7. The test we simulate
// =====================================================================
s = pres.addSlide({ masterName: 'CENTER', sectionTitle: 'Method' });
s.addText('The Test: Where Contact Forms and Forces Act', { placeholder: 'title' });
s.addImage({ path: IMG + 'loading_v2.png', x: (W - 4.35 * (2450 / 941)) / 2, y: 1.2, w: 4.35 * (2450 / 941), h: 4.35, altText: 'Loading set-up: toe squeezes and slides on the separator waist; section shows the skin pad with normal force Fn and friction force Ft' });
T(s, [{ text: '(a) ', options: { bold: true } }, { text: 'The toe presses on the narrow waist (orange patch), then slides along the height. The base end is held.', options: {} }],
  { x: M, y: 5.75, w: 5.6, h: 0.6, fontSize: 12, color: C.text1 });
T(s, [{ text: '(b) ', options: { bold: true } }, { text: 'Section through the waist: squeezing gives the normal force Fn on the skin, sliding gives the friction force Ft.', options: {} }],
  { x: 6.55, y: 5.75, w: W - M - 6.55, h: 0.6, fontSize: 12, color: C.text1 });
takeaway(s, 'Every design gets the same squeeze (1 mm), slide (1 mm), materials and friction (0.6), so they compare fairly.');
s.addNotes('Separator geometry is the CAD used in Abaqus: 30 by 20 mm ends, 22.5 by 15 mm waist, 20 mm tall, parabolic waist. Texture studies use a small periodic patch of the contact under the same pressure.');

// =====================================================================
// 8. Stages overview
// =====================================================================
pres.addSection({ title: 'Stages' });
s = pres.addSlide({ masterName: 'CENTER', sectionTitle: 'Stages' });
s.addText('Stages: What Went Wrong and What Changed', { placeholder: 'title' });
const S = (a, b, c, d) => [{ text: a, options: { bold: true, fill: { color: HEX.pale }, valign: 'middle' } },
  { text: b, options: { valign: 'middle' } }, { text: c, options: { valign: 'middle', fill: { color: HEX.beige } } }, { text: d, options: { valign: 'middle', fill: { color: HEX.blue } } }];
s.addTable([
  tblHead(['Stage', 'First result', 'What was wrong', 'What we changed']),
  S('Stage 0 · Plain silicone', 'Friction ratio 0.17, oddly low', 'The skin had barely started to slide (only 5–8% of the patch slipping)', 'Slid further: the ratio climbs to 0.59 at 8 mm, matching the 0.6 put in'),
  S('Stage 1 · Four textures', 'Lattice −30% friction; cactus −95% sweat', 'Each texture had its own flat control, and the controls disagreed 17× in pressure; one solve had not converged', 'One shared flat control; every case slid fully; sweat re-checked with a second solver'),
  S('Stage 2 · Shared baseline + 2 new ideas', 'No texture lowers dry friction; wet ranking flips', 'Nobody knows if sweat makes silicone on skin grippier or more slippery', 'Ran both cases (friction falls to 0.34 or rises to ~1.1); judged designs on sweat removal'),
  S('Stage 3 · Abaqus check', 'PINN pressure 2–3× Abaqus', 'The two models solved different set-ups: two pads against one pad', 'Rebuilt the PINN on the same CAD and set-up: now within 10–20%'),
  S('Stage 4 · Three cactus-type designs', 'Separate slots: −55% sweat', 'Sweat still had to cross the solid strips between slots', 'Joined the slots into channels that reach the edge: −91% sweat, same grip'),
], { x: M, y: 1.3, w: W - 2 * M, colW: [2.3, 2.75, 3.75, 3.63], fontSize: 12.5, border: { type: 'solid', pt: 0.5, color: HEX.line }, margin: [0.05, 0.08, 0.05, 0.08], rowH: [0.42, 0.9, 0.9, 0.9, 0.9, 0.9] });
takeaway(s, 'Each stage removed a reason the previous numbers could not be trusted.');
s.addNotes('Stage 2 friction cases: falling branch from Gefen et al. (0.6 to 0.34 at saturation); rising branch assumed (up to about 1.05 to 1.2 depending on the study). The cactus study used 1.2, the others 1.05.');

// =====================================================================
// 9. Stages 0-2 evidence
// =====================================================================
s = pres.addSlide({ masterName: 'STAGE', sectionTitle: 'Stages' });
s.addText('Stages 0–2: What the Fixes Changed', { placeholder: 'title' });
pills(s, [0, 1, 2]);
const xs = [0.5, 1, 2, 3, 4, 5, 8];
s.addChart(pres.charts.SCATTER, [
  { name: 'X', values: xs },
  { name: 'PINN friction ratio', values: [0.08, 0.175, 0.319, 0.397, 0.419, 0.471, 0.59] },
  { name: 'Friction put in (0.6)', values: xs.map(() => 0.6) },
], { x: M, y: 1.3, w: 6.6, h: 4.15, chartColors: [HEX.navy, HEX.gold], lineSize: 2.5, lineDataSymbol: 'none',
  showTitle: true, title: 'Friction ratio vs how far the skin slides', titleFontSize: 14, titleColor: HEX.ink, titleFontFace: '+mn-lt',
  showValAxisTitle: true, valAxisTitle: 'friction ÷ normal force', valAxisTitleFontSize: 12, valAxisMinVal: 0, valAxisMaxVal: 0.7, valAxisMajorUnit: 0.1,
  showCatAxisTitle: true, catAxisTitle: 'slide distance (mm)', catAxisTitleFontSize: 12, catAxisMinVal: 0, catAxisMaxVal: 8.5,
  valAxisLabelColor: HEX.ink, catAxisLabelColor: HEX.ink, valAxisLabelFontSize: 11, catAxisLabelFontSize: 11, valAxisLabelFontFace: '+mn-lt', catAxisLabelFontFace: '+mn-lt',
  valGridLine: { color: 'E5E5E5', size: 0.5 }, catGridLine: { style: 'none' }, showLegend: true, legendPos: 'b', legendFontSize: 11, legendFontFace: '+mn-lt' });
T(s, 'At 1 mm the skin is still mostly stuck (0.17). It fully slides by about 8 mm, where the ratio reaches the 0.6 that was put in: the contact model works.',
  { x: M, y: 5.5, w: 6.6, h: 0.75, fontSize: 12, color: C.text1 });
const ba = [['17× → 1', 'Flat controls', 'Each texture first had its own flat control (peak pressures 22 to 449 kPa). Now one shared control.'],
  ['−30% → 0%', 'Lattice dry friction', 'The "win" compared a stuck lattice with a sliding control. Fully sliding, both read 0.60.'],
  ['−95% → −55%', 'Cactus sweat film', 'The first sweat solve had not converged. An independent solver gives −55%.']];
ba.forEach((b, i) => {
  const y = 1.3 + i * 1.62;
  box(s, 7.4, y, W - M - 7.4, 1.45, i === 2 ? C.accent4 : C.accent6, b[1]);
  T(s, b[0], { x: 7.55, y, w: 2.15, h: 1.45, fontSize: 22, bold: true, color: C.accent2, valign: 'middle' });
  T(s, [{ text: b[1], options: { bold: true, breakLine: true } }, { text: b[2], options: {} }], { x: 9.75, y: y + 0.12, w: W - M - 9.9, h: 1.25, fontSize: 12.5 });
});
takeaway(s, 'Fair comparisons removed both headline "wins" of Stage 1 and showed where texture really helps: sweat.');
s.addNotes('Chart: mean of the training runs at each slide distance, two-pad plain-silicone baseline. The 12 mm point is left out because the skin starts to lose contact there.');

// =====================================================================
// 10. Stage 3 Abaqus
// =====================================================================
s = pres.addSlide({ masterName: 'STAGE', sectionTitle: 'Stages' });
s.addText('Stage 3: Matching the Abaqus Simulation', { placeholder: 'title' });
pills(s, [3]);
s.addImage({ path: IMG + 'abq_maps_v2.png', x: M, y: 1.3, w: 7.2, h: 7.2 / (1639 / 835), altText: 'Contact pressure maps on the skin face: Abaqus and matched PINN' });
T(s, 'Each square is one Abaqus skin node; darker means more pressure. Both show high pressure at the fixed-base end, little at the free top, and no contact at the side edges.',
  { x: M, y: 4.95, w: 7.2, h: 0.65, fontSize: 12, color: C.text1 });
const A3 = (a, b, c, d) => [{ text: a, options: { bold: true, fill: { color: HEX.pale } } }, { text: b, options: { align: 'center' } }, { text: c, options: { align: 'center', color: HEX.ink } }, { text: d, options: { align: 'center', bold: true, fill: { color: HEX.blue } } }];
s.addTable([
  tblHead(['', 'Abaqus', 'First PINN', 'Matched PINN']),
  A3('Average pressure', '31 kPa', '71 kPa', '34 kPa'),
  A3('Normal force', '4.3 N', '15.0 N', '5.1 N'),
  A3('Skin in contact', '69%', '90%', '73%'),
  A3('Map agreement', '—', '—', 'r = 0.96'),
], { x: 7.95, y: 1.3, w: W - M - 7.95, colW: [1.55, 1.05, 1.1, 1.23], fontSize: 12.5, border: { type: 'solid', pt: 0.5, color: HEX.line }, margin: [0.04, 0.06, 0.04, 0.06], rowH: 0.42, valign: 'middle' });
box(s, 7.95, 3.6, W - M - 7.95, 2.05, C.accent4, 'what changed');
T(s, [{ text: 'What changed', options: { bold: true, color: C.accent2, breakLine: true } },
  { text: 'Abaqus pressed one pad on a separator held only at its base, so the separator leans away and loses much of the 1 mm squeeze. The first PINN pressed from both sides, so it could not. Rebuilt with the same CAD (exact parabolic waist), one pad and the same materials, the PINN agrees.', options: {} }],
  { x: 8.1, y: 3.68, w: W - M - 8.25, h: 1.9, fontSize: 13 });
takeaway(s, 'Once both solve the same problem, the PINN reproduces Abaqus, which supports its use for the texture study.');
s.addNotes('Forces on both sides are nodal estimates because the Abaqus reports carry no reaction forces. The separator face moves back 0.35 mm at the base end of the pad and 0.77 mm at the top end. Two PINN seeds agree within 1 to 5%.');

// =====================================================================
// 11. Result: cactus
// =====================================================================
pres.addSection({ title: 'Results' });
s = pres.addSlide({ masterName: 'CENTER', sectionTitle: 'Results' });
s.addText('Result: Cactus Slots Halve the Trapped Sweat', { placeholder: 'title' });
s.addImage({ path: IMG + 'sweat_maps.png', x: M, y: 1.2, w: 4.98 * 0.983, h: 4.98, altText: 'Sweat held, as % of the flat-silicone mean: flat silicone vs cactus slots' });
box(s, 5.6, 1.25, 3.45, 1.75, C.accent6, 'how to read');
T(s, [{ text: 'How to read it', options: { bold: true, breakLine: true } },
  { text: 'Each strip is a small piece of the contact, seen from the skin. Darker blue means more sweat held between skin and silicone. Orange outlines are the slots.', options: {} }],
  { x: 5.72, y: 1.32, w: 3.22, h: 1.62, fontSize: 12 });
stat(s, 5.6, 3.1, 3.45, '−55%', 'sweat retained vs flat silicone (100% → 45%)', 30);
stat(s, 5.6, 4.15, 3.45, 'Grip kept', 'dry friction the same as flat silicone', 30);
stat(s, 5.6, 5.2, 3.45, '2.2×', 'local pressure at slot rims: the mildest of all textures', 30);
box(s, 9.3, 1.25, W - M - 9.3, 4.95, C.accent4, 'why not lower friction');
T(s, 'Why not aim for lower friction?', { x: 9.45, y: 1.33, w: W - M - 9.6, h: 0.4, fontSize: 14, bold: true, color: C.accent2 });
T(s, [
  { text: 'A separator has to stay put. With less grip it slips or rotates between the toes and stops correcting them.', options: { bullet: true, breakLine: true } },
  { text: 'A slipping separator rubs back and forth: more shear cycles on soft, wet skin, which is how blisters and tears start.', options: { bullet: true, breakLine: true } },
  { text: 'So the target is a steady, dry contact, not a slippery one. Cactus slots remove sweat and keep the grip.', options: { bullet: true } },
], { x: 9.45, y: 1.8, w: W - M - 9.6, h: 4.3, fontSize: 14, paraSpaceAfter: 10 });
takeaway(s, 'Cactus slots: half the trapped sweat, the same hold on the toe.');
s.addNotes('Sweat film from the finite-volume moisture model on a periodic patch (slots 0.30 mm wide, 1.2 mm long, 0.25 mm deep, 0.1 mm rounded rims), same solver for both. The ratio depends on the assumed film law, so read it as a ranking. Pressure ratio is the 99th-percentile contact pressure.');

// =====================================================================
// 12. Scoreboard
// =====================================================================
s = pres.addSlide({ masterName: 'CENTER', sectionTitle: 'Results' });
s.addText('All Designs Side by Side', { placeholder: 'title' });
const cats = ['Cactus slots', 'Absorbent channels', 'Tree-frog pillars', 'Open lattice'];
const barOpts = (title, fmt, max) => ({ barDir: 'bar', catAxisOrientation: 'maxMin', chartColors: [HEX.navy, HEX.gold, 'A6A6A6', 'A6A6A6'],
  showTitle: true, title, titleFontSize: 14, titleColor: HEX.ink, titleFontFace: '+mn-lt',
  showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: fmt, dataLabelFontSize: 13, dataLabelColor: HEX.ink, dataLabelFontFace: '+mn-lt', dataLabelFontBold: true,
  valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: max, valGridLine: { style: 'none' }, catGridLine: { style: 'none' },
  catAxisLabelColor: HEX.ink, catAxisLabelFontSize: 13, catAxisLabelFontFace: '+mn-lt', showLegend: false, barGapWidthPct: 55 });
s.addChart(pres.charts.BAR, [{ name: 'Less trapped sweat (%)', labels: cats, values: [55, 49, 30, 25] }],
  Object.assign({ x: M, y: 1.25, w: 6.0, h: 3.7 }, barOpts('Less trapped sweat than flat silicone (%)', '0"%"', 68)));
s.addChart(pres.charts.BAR, [{ name: 'Pressure peak vs flat', labels: cats, values: [2.2, 2.9, 9.1, 4.7] }],
  Object.assign({ x: 6.88, y: 1.25, w: 6.0, h: 3.7 }, barOpts('Local pressure peak vs flat (×)', '0.0"×"', 11)));
box(s, M, 5.05, 6.0, 1.15, C.accent6, 'read left');
T(s, [{ text: 'Higher is better. ', options: { bold: true } }, { text: 'Share of the sweat film removed compared with plain silicone under the same squeeze.', options: {} }],
  { x: M + 0.12, y: 5.12, w: 5.76, h: 1.0, fontSize: 12.5, valign: 'middle' });
box(s, 6.88, 5.05, 6.0, 1.15, C.accent6, 'read right');
T(s, [{ text: 'Lower is kinder to skin. ', options: { bold: true } }, { text: 'Texture edges concentrate pressure; this is the 99th-percentile pressure divided by flat. Snake and beetle were dropped at Stage 1.', options: {} }],
  { x: 7.0, y: 5.12, w: 5.76, h: 1.0, fontSize: 12.5, valign: 'middle' });
takeaway(s, 'Winner: cactus slots (most sweat removed, smallest pressure cost), refined in Stage 4. Runner-up: absorbent channels.');
s.addNotes('All four designs run in Stage 2 against flat controls on the same engine and loads. Dry friction at full sliding was 0.60 for cactus, pillars and lattice and 0.56 for the absorbent design (from its assumed absorbent).');


// =====================================================================
// 13. Stage 4: deeper into the cactus family
// =====================================================================
s = pres.addSlide({ masterName: 'STAGE', sectionTitle: 'Results' });
s.addText('Stage 4: Deeper into the Cactus Family', { placeholder: 'title' });
pills(s, [4]);
T(s, 'Three designs of the same type. Same contact area, toe load and slide for all; only the slot layout changes.', { x: M, y: 1.12, w: W - 2 * M, h: 0.35, fontSize: 13, color: C.text1 });
const d4 = [
  ['A', 'FIRST DESIGN', C.accent5, 'A · Separate slots', "The first cactus design; the toe slides across them.", ['−55%', 'same (0.60)', '2.3×'], C.accent6],
  ['B', 'BEST', C.accent1, 'B · Continuous channels', 'Slots joined into channels that run out to the edge.', ['−91%', 'same (0.60)', '2.5×'], C.accent4],
  ['C', 'NO GAIN', C.accent5, 'C · Separate slots, turned', 'Same slots, but the toe slides along them.', ['−55%', 'same (0.59)', '2.8×'], C.accent6],
];
const c4w = (7.55 - 0.4) / 3;
d4.forEach((d, i) => {
  const x = M + i * (c4w + 0.2), y = 1.6, h = 4.6;
  box(s, x, y, c4w, h, d[6], d[3]);
  s.addText(d[1], { shape: pres.shapes.ROUNDED_RECTANGLE, x: x + 0.15, y: y + 0.13, w: 1.4, h: 0.3, rectRadius: 0.15, fill: { color: d[2] }, line: { color: d[2] },
    color: C.background1, bold: true, fontSize: 10.5, align: 'center', valign: 'middle', margin: 0, objectName: `${d[3]} badge` });
  s.addImage({ path: IMG + `stage4_${d[0]}.png`, x: x + (c4w - 2.0) / 2, y: y + 0.5, w: 2.0, h: 2.0 * 611 / 554, altText: `${d[3]}: top view with toe slide and sweat path` });
  T(s, d[3], { x: x + 0.12, y: y + 2.72, w: c4w - 0.24, h: 0.35, fontSize: 14, bold: true });
  T(s, d[4], { x: x + 0.12, y: y + 3.07, w: c4w - 0.24, h: 0.55, fontSize: 12, color: C.text1 });
  T(s, [
    { text: 'Sweat  ', options: {} }, { text: d[5][0], options: { bold: true, color: i === 1 ? C.accent1 : C.text1, breakLine: true } },
    { text: 'Grip  ', options: {} }, { text: d[5][1], options: { bold: true, breakLine: true } },
    { text: 'Pressure peak  ', options: {} }, { text: d[5][2], options: { bold: true } },
  ], { x: x + 0.12, y: y + 3.66, w: c4w - 0.24, h: 0.88, fontSize: 12.5, paraSpaceAfter: 2 });
});
s.addChart(pres.charts.BAR, [{ name: 'Sweat retained', labels: ['Flat silicone', 'A · Separate slots', 'B · Continuous', 'C · Slots, turned'], values: [100, 44.66, 9.45, 45.23] }],
  { x: 8.2, y: 1.6, w: W - M - 8.2, h: 3.55, barDir: 'bar', catAxisOrientation: 'maxMin', chartColors: ['7F7F7F', 'A6A6A6', HEX.navy, 'A6A6A6'],
    showTitle: true, title: 'Sweat retained (flat silicone = 100%)', titleFontSize: 14, titleColor: HEX.ink, titleFontFace: '+mn-lt',
    showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '0"%"', dataLabelFontSize: 13, dataLabelColor: HEX.ink, dataLabelFontFace: '+mn-lt', dataLabelFontBold: true,
    valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 128, valGridLine: { style: 'none' }, catGridLine: { style: 'none' },
    catAxisLabelColor: HEX.ink, catAxisLabelFontSize: 12, catAxisLabelFontFace: '+mn-lt', showLegend: false, barGapWidthPct: 50 });
box(s, 8.2, 5.25, W - M - 8.2, 0.95, C.accent6, 'how to read');
T(s, [{ text: 'Gold arrow: ', options: { bold: true, color: C.accent2 } }, { text: 'the way the toe slides. ', options: {} },
  { text: 'Blue arrows: ', options: { bold: true, color: '2F9BE0' } }, { text: 'where sweat drains. Shorter bar = drier skin.', options: {} }],
  { x: 8.32, y: 5.3, w: W - M - 8.44, h: 0.85, fontSize: 12.5, valign: 'middle' });
takeaway(s, 'Channels that reach the edge retain 9% of the flat-silicone sweat instead of 45%, with the same grip and a similar pressure cost.');
s.addNotes('Same cactus engine as Stage 2, dry squeeze plus 1 mm slide, one run per design, then the sweat-film solve. All three have 77% contact area; B is 0.23 mm wide so its open area equals A. The flat control and design A reproduce the Stage 2 result (separate slots at 45% of flat). Turning the slide direction (C) lowers skin stress a little but raises the pressure peak at the slot ends; both changes are inside the model error, so alignment is not worth chasing. Caveats: 1 x 4.5 mm patch, sweat model based on gap shape only, and B assumes every channel reaches an open edge.');

// =====================================================================
// 13b. The winner, with the three cactus variants
// =====================================================================
s = pres.addSlide({ masterName: 'CENTER', sectionTitle: 'Results' });
s.addText('The Winner: Continuous Cactus Channels', { placeholder: 'title' });
{
  const RA = 1291 / 1125;
  box(s, M, 1.25, 6.2, 4.95, C.accent4, 'winner card');
  s.addText('WINNER', { shape: pres.shapes.ROUNDED_RECTANGLE, x: M + 0.2, y: 1.42, w: 1.3, h: 0.36, rectRadius: 0.18, fill: { color: C.accent1 }, line: { color: C.accent1 },
    color: C.background1, bold: true, fontSize: 13, align: 'center', valign: 'middle', margin: 0, objectName: 'winner badge' });
  s.addImage({ path: IMG + 'render_cactus_B.png', x: M + (6.2 - 3.7) / 2, y: 1.85, w: 3.7, h: 3.7 / RA, altText: 'Toe separator with continuous cactus channels around the waist' });
  T(s, 'Continuous channels', { x: M + 0.2, y: 5.12, w: 5.8, h: 0.45, fontSize: 22, bold: true, align: 'center', color: C.accent1 });
  T(s, 'Cactus slots joined into channels 0.23 mm wide and 0.25 mm deep, open to the edges of the contact', { x: M + 0.3, y: 5.55, w: 5.6, h: 0.55, fontSize: 13, align: 'center', color: C.text1 });
  const rx = M + 6.45, rw = W - M - rx;
  const st = [['−91%', 'sweat retained vs flat silicone (9% vs 100%)'], ['0.60', 'friction coefficient, same as flat: grip is kept'], ['2.5×', 'peak contact pressure vs flat (separate slots: 2.3×)']];
  const sw = (rw - 0.3) / 3;
  st.forEach((c, i) => {
    const x = rx + i * (sw + 0.15);
    box(s, x, 1.25, sw, 1.45, C.accent6, `stat ${i + 1}`);
    T(s, c[0], { x: x + 0.1, y: 1.3, w: sw - 0.2, h: 0.6, fontSize: 28, bold: true, align: 'center', valign: 'middle', color: i === 0 ? C.accent1 : C.accent2 });
    T(s, c[1], { x: x + 0.1, y: 1.92, w: sw - 0.2, h: 0.72, fontSize: 12, align: 'center', color: C.text1 });
  });
  T(s, 'The other cactus variants', { x: rx, y: 2.86, w: rw, h: 0.36, fontSize: 15, bold: true });
  const alt = [['cactus_A', 'Separate slots (first design)', 'FIRST DESIGN', 'Sweat −55%: sweat still has to cross the solid strips between slots. Grip 0.60, peak 2.3×.'],
               ['cactus_C', 'Slots turned to the slide', 'NO GAIN', 'Sweat −55%, the same as separate slots. Grip 0.59, peak 2.8×: turning them only moves the pressure peak.']];
  alt.forEach((a, i) => {
    const y = 3.28 + i * 1.5;
    box(s, rx, y, rw, 1.38, C.accent6, a[1]);
    const iw = 1.45;
    s.addImage({ path: IMG + `render_${a[0]}.png`, x: rx + 0.1, y: y + (1.38 - iw / RA) / 2, w: iw, h: iw / RA, altText: `Toe separator with ${a[1].toLowerCase()}` });
    s.addText(a[2], { shape: pres.shapes.ROUNDED_RECTANGLE, x: rx + 1.7, y: y + 0.12, w: 1.25, h: 0.28, rectRadius: 0.14, fill: { color: C.accent5 }, line: { color: C.accent5 },
      color: C.background1, bold: true, fontSize: 10, align: 'center', valign: 'middle', margin: 0, objectName: `${a[1]} badge` });
    T(s, a[1], { x: rx + 3.05, y: y + 0.08, w: rw - 3.15, h: 0.36, fontSize: 14, bold: true, valign: 'middle' });
    T(s, a[3], { x: rx + 1.7, y: y + 0.48, w: rw - 1.8, h: 0.85, fontSize: 12.5 });
  });
}
takeaway(s, 'Recommended design: continuous cactus channels. They remove the most sweat (91%) and keep the grip of plain silicone.');
s.addNotes('All three cactus variants have the same contact area (77%), toe load and 1 mm slide; only the slot layout changes. Continuous channels work only if every channel reaches an open edge; a blocked channel behaves like a separate slot. The pressure peak rises slightly (2.5× vs 2.3×), inside the model error.');

// =====================================================================
// 13a. How the sweat model works (fin analogy)
// =====================================================================
pres.addSection({ title: 'Validation' });
s = pres.addSlide({ masterName: 'CENTER', sectionTitle: 'Validation' });
s.addText('How the Sweat Model Works', { placeholder: 'title' });
box(s, M, 1.25, 7.55, 1.55, C.accent4, 'equation card');
T(s, [{ text: '∇·( M(h) ∇w ) − k(h)·w + S = 0', options: { fontSize: 26, italic: true, breakLine: true } },
      { text: 'M(h) = D', options: { fontSize: 18, italic: true } }, { text: '0', options: { fontSize: 18, italic: true, subscript: true } }, { text: ' (h / h', options: { fontSize: 18, italic: true } }, { text: 'ref', options: { fontSize: 18, italic: true, subscript: true } }, { text: ')³ + D', options: { fontSize: 18, italic: true } }, { text: 'f', options: { fontSize: 18, italic: true, subscript: true } }],
  { x: M + 0.2, y: 1.32, w: 7.15, h: 1.4, align: 'center', valign: 'middle', fontFace: 'Cambria', paraSpaceAfter: 6 });
T(s, 'Same form as a cooling fin with internal heat generation:', { x: M, y: 2.95, w: 7.55, h: 0.35, fontSize: 14, bold: true });
const TD = (a, b, c, d) => [{ text: a, options: { bold: true, italic: true, fill: { color: HEX.pale }, valign: 'middle', align: 'center' } },
  { text: b, options: { valign: 'middle' } }, { text: c, options: { valign: 'middle', fill: { color: HEX.blue } } }, { text: d, options: { valign: 'middle' } }];
s.addTable([
  tblHead(['Term', 'Sweat model', 'Fin analogy', 'Value used']),
  TD('w', 'Sweat held per unit area', 'Temperature', 'output, as % of flat'),
  TD('S', 'Sweat produced by the skin', 'Heat generation', '≈ 1 mg/cm²/min (active)'),
  TD('M(h)', 'Sideways flow through the gap, ∝ h³ (parallel-plate flow)', 'Conductivity', 'D₀ = 2 mm²/s at 0.25 mm'),
  TD('k(h)', 'Evaporation where the gap is open', 'Surface heat loss', '0.002 /s'),
  TD('w = 0', 'Open edges of the contact, where sweat escapes', 'Ends held at ambient', '4.5 mm patch'),
], { x: M, y: 3.33, w: 7.55, colW: [0.85, 2.95, 1.65, 2.1], fontSize: 12, border: { type: 'solid', pt: 0.5, color: HEX.line }, margin: [0.04, 0.07, 0.04, 0.07], rowH: [0.36, 0.44, 0.44, 0.58, 0.44, 0.58] });
const rx2 = M + 7.85, rw2 = W - M - rx2;
const how = [['Gap h comes from the PINN', 'The deformed geometry after the squeeze and slide. Where skin touches silicone, h = 2 µm (skin roughness).'],
             ['Solved by finite volume', '64 × 300 cells, one direct sparse solve per design. No neural network in this step.'],
             ['Reported as % of flat silicone', 'Mean w for each design divided by the flat-silicone value, under the same load and sweat rate.']];
how.forEach((h, i) => {
  const y = 1.25 + i * 1.65;
  box(s, rx2, y, rw2, 1.5, i === 2 ? C.accent4 : C.accent6, h[0]);
  T(s, [{ text: h[0], options: { bold: true, color: i === 2 ? C.accent2 : C.accent1, breakLine: true } }, { text: h[1], options: {} }],
    { x: rx2 + 0.15, y: y + 0.1, w: rw2 - 0.3, h: 1.3, fontSize: 13.5, paraSpaceAfter: 3, valign: 'middle' });
});
takeaway(s, 'Sweat is treated like heat in a fin: produced everywhere, carried through the gaps, removed at the open edges.');
s.addNotes('The cubic dependence on gap is the same scaling as pressure-driven flow between parallel plates (the Reynolds lubrication equation), so a 0.2 mm channel carries about a million times more than a 2 µm contact. The constants D0, D_f, k0 and h_e are assumed, not measured; the next slide shows how much the result depends on them. A PINN version of this solve was tried first and could not handle the million-fold jump at slot edges, so the finite-volume solver is used.');

// =====================================================================
// 13b. Checking the sweat model
// =====================================================================
s = pres.addSlide({ masterName: 'CENTER', sectionTitle: 'Validation' });
s.addText('Checking the Sweat Model', { placeholder: 'title' });
s.addImage({ path: IMG + 'sweat_model_checks.png', x: M + 0.35, y: 1.2, w: W - 2 * M - 0.7, h: (W - 2 * M - 0.7) / (3400 / 1180), altText: 'Sweat model checks: solver vs exact fin solution; one-at-a-time sensitivity; 300 random constant sets' });
const chk = [['0.001%', 'error vs the exact fin solution (2nd-order convergence)'], ['< 0.15%', 'change with 4× finer cells'],
             ['300 / 300', 'random constant sets where channels are best'], ['36–98%', 'channel sweat reduction across those sets (median 87%)']];
const cw2 = (W - 2 * M - 0.45) / 4;
chk.forEach((c, i) => {
  const x = M + i * (cw2 + 0.15);
  box(s, x, 5.2, cw2, 1.05, C.accent6, c[0]);
  T(s, c[0], { x: x + 0.1, y: 5.22, w: cw2 - 0.2, h: 0.45, fontSize: 22, bold: true, align: 'center', color: i < 2 ? C.accent1 : C.accent2 });
  T(s, c[1], { x: x + 0.1, y: 5.66, w: cw2 - 0.2, h: 0.55, fontSize: 11.5, align: 'center', color: C.text1 });
});
takeaway(s, 'The solver is exact and the ranking never changes; the size of the gain still needs an experiment.');
s.addNotes('Verification, not validation: the fin-solution test shows the code solves the equation correctly, not that the equation describes real sweat. Mass balance closes to 1 part in 10^12; 95-99% of the sweat leaves at the edges and only 1-5% evaporates, so humidity and temperature barely matter. The model is linear, so sweat rate (person, activity) cancels exactly in every percentage. The spread comes from the flow constants D0 and D_f, which only a bench test can pin down: coupons pressed on glass or a skin simulant, dyed artificial sweat, wet area or clearing time. Left out: capillarity and wettability, vapour through the silicone, absorption into skin.');

// =====================================================================
// 13. Future work: manufacturing
// =====================================================================
pres.addSection({ title: 'Future work' });
s = pres.addSlide({ masterName: 'CENTER', sectionTitle: 'Future work' });
s.addText('Future Work: Making the Channelled Separator', { placeholder: 'title' });
const mstep = chevrons(s, ['1 · Design', '2 · Print mould', '3 · Cast silicone', '4 · Inspect', '5 · Test'], M, 1.25, W - 2 * M, 0.6, { fontSize: 14 });
const msub = [
  'Channels 0.23 mm wide and 0.25 mm deep, rims rounded 0.1 mm, running around the waist and out to the edges of the toe contact.',
  'Two-part mould in high-detail resin (SLA printing, ~50 µm detail). Post-cure and seal it so it does not stop silicone curing.',
  'Medical-grade platinum-cure silicone, soft grade (~1 MPa, as modelled). Degas under vacuum so bubbles do not fill the channels.',
  'Measure channel width and depth under a microscope; check every channel is open to the edge; trim flash.',
  'Wet friction on real skin with artificial sweat, sweat-clearing time, wash-and-wear cycles, skin-safety (ISO 10993).',
];
msub.forEach((t, i) => {
  outlineBox(s, M + i * mstep, 1.98, mstep - 0.06, 1.85, `step ${i + 1} detail`);
  T(s, t, { x: M + i * mstep + 0.1, y: 2.05, w: mstep - 0.26, h: 1.72, fontSize: 13 });
});
const lc = (W - 2 * M - 0.5) / 3;
[['Watch-outs from the simulations', 'Every channel must reach an open edge: a blocked channel behaves like a separate slot (−55% instead of −91%). Keep rims rounded.', C.accent6, C.text1],
 ['Scale-up', 'Once the design is fixed: liquid silicone injection moulding with a machined steel tool, which holds sub-millimetre features and makes parts in seconds.', C.accent6, C.text1],
 ['Runner-up: absorbent channels', 'Over-mould absorbent strips into the channels. First test whether the absorbent survives washing and keeps its shape under toe load.', C.accent4, C.accent2]].forEach((c, i) => {
  const x = M + i * (lc + 0.25);
  box(s, x, 4.05, lc, 1.75, c[2], c[0]);
  T(s, [{ text: c[0], options: { bold: true, color: c[3], breakLine: true } }, { text: c[1], options: {} }], { x: x + 0.15, y: 4.13, w: lc - 0.3, h: 1.6, fontSize: 14 });
});
takeaway(s, 'Next: build it and test wet friction on real skin, the one question the simulations cannot settle.');
s.addNotes('Proposed route. SLA resin can inhibit platinum-cure silicone, so moulds need a full post-cure or a sealing coat. The bench test also settles whether sweat makes silicone on skin grippier or more slippery, which decides the wet ranking.');

// =====================================================================
// 14. References
// =====================================================================
s = pres.addSlide({ masterName: 'CENTER', sectionTitle: 'Future work' });
s.addText('References', { placeholder: 'title' });
const refs = [
  'Illgner U, Budny T, Hoyer M, Wetz HH. Clinical acceptance, reasons for rejection, and reduction of in-shoe peak pressure with interdigital silicone orthoses. J Am Podiatr Med Assoc. 2014;104(1):30–33.',
  'Ju J, Bai H, Zheng Y, Zhao T, Fang R, Jiang L. A multi-structural and multi-functional integrated fog collection system in cactus. Nat Commun. 2012;3:1247.',
  'Gefen A, et al. Moisture-responsive friction adaptability: rethinking the conventional skin–silicone interfaces in pressure injury prevention dressing designs. Int Wound J. 2026;23:e70860.',
  'Federle W, Barnes WJP, Baumgartner W, Drechsler P, Smith JM. Wet but not slippery: boundary friction in tree frog adhesive toe pads. J R Soc Interface. 2006;3(10):689–697.',
  'Baum MJ, Heepe L, Fadeeva E, Gorb SN. Dry friction of microstructured polymer surfaces inspired by snake skin. Beilstein J Nanotechnol. 2014;5. doi:10.3762/bjnano.5.122.',
  'Parker AR, Lawrence CR. Water capture by a desert beetle. Nature. 2001;414:33–34.',
  'Zhang M, Mak AFT. In vivo friction properties of human skin. Prosthet Orthot Int. 1999;23(2):135–141.',
];
T(s, refs.map((r, i) => ({ text: `[${i + 1}]  ${r}`, options: { breakLine: i < refs.length - 1 } })), { x: M + 0.3, y: 1.35, w: W - 2 * M - 0.6, h: 5.3, fontSize: 13.5, paraSpaceAfter: 10 });

(async () => {
  const out = '/home/claude/deck/Biomimetic_Surface_Design_for_Orthotics.pptx';
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log('wrote', out);
})();
