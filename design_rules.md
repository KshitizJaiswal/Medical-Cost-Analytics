# DESIGN RULES: Human-Made, Not AI-Looking UI

> Place this file in the project root (and/or paste into Antigravity's Rules setting) so it applies to every prompt. These rules override default styling habits. If a rule conflicts with a quick default, follow the rule.

---

## 0. Core Principle

Design with **intent and restraint**. Every color, font, spacing value and layout choice must come from the tokens and rules in this file, not from habit. A good result looks like a small studio designed it by hand: few colors, strong typography, plain honest copy, uneven and purposeful layouts.

---

## 1. Hard Bans (never do these)

**Visual**
- No purple, indigo, blue-to-pink or any rainbow gradients. No gradient text.
- No glowing blobs, orbs, mesh gradients or floating blurred shapes in backgrounds.
- No glassmorphism (frosted blur panels, `backdrop-filter: blur`) as a style.
- No neon glows, colored box-shadows or "shine" effects.
- No emojis used as icons or decoration.
- No dark-mode-by-default with neon accents.
- No shadows on every element. No border-radius above 12px as a blanket style.
- No pill-shaped everything (buttons, tags, inputs, cards all fully rounded).

**Layout**
- No default layout of: centered hero, big headline, subtitle, two buttons, then a 3-column grid of identical cards.
- No repeating the same card grid for every section.
- No "bento grid" unless the content genuinely needs it.
- No oversized empty hero with a fake dashboard screenshot.

**Typography**
- No Inter, Roboto, Arial or system-ui as the deliberate design font.
- No more than 2 font families.
- No light gray text on white below accessible contrast.

**Copy**
- Banned words: *unlock, seamless, revolutionize, empower, elevate, supercharge, next-gen, cutting-edge, game-changer, leverage, harness, effortless, streamline, delve, journey, tapestry, "in today's fast-paced world"*.
- No fake stats ("10k+ users", "99.9% uptime"), fake testimonials, fake logos, or lorem ipsum.
- No exclamation marks in headings. No taglines made of three buzzwords.

**Components**
- No default, unthemed component-library look (stock shadcn, stock Material, stock Bootstrap). Always customize tokens.
- No icon in a colored circle above every feature heading.
- No decorative icons that carry no meaning.

---

## 2. Design Tokens (single source of truth)

Define once in `styles/tokens.css` and use **only** these variables. Do not hardcode hex values elsewhere.

```css
:root {
  /* Color: max 4 core colors + neutrals */
  --bg:        #F6F3EE;   /* warm off-white */
  --surface:   #FFFFFF;   /* used sparingly */
  --text:      #1B1B1B;   /* near-black, never pure #000 */
  --muted:     #6B6A66;   /* secondary text */
  --line:      #DAD6CD;   /* 1px borders */
  --accent:    #C8452B;   /* ONE accent, used rarely */

  /* Typography */
  --font-heading: "Fraunces", Georgia, serif;
  --font-body:    "DM Sans", "Helvetica Neue", sans-serif;
  --font-mono:    "JetBrains Mono", monospace; /* only for code/numbers */

  /* Type scale (1.25 ratio) */
  --fs-xs: 0.8rem;
  --fs-sm: 0.9rem;
  --fs-base: 1rem;
  --fs-lg: 1.25rem;
  --fs-xl: 1.563rem;
  --fs-2xl: 2.441rem;
  --fs-3xl: 3.815rem;
  --fs-hero: clamp(3rem, 8vw, 6.5rem);

  /* Spacing scale */
  --s-1: 4px;  --s-2: 8px;  --s-3: 16px; --s-4: 24px;
  --s-5: 48px; --s-6: 96px; --s-7: 160px;

  /* Shape */
  --radius: 4px;          /* small, consistent */
  --border: 1px solid var(--line);
}
```

The palette and fonts above are the **default theme**. If the user supplies their own palette or fonts, replace the token values and keep every other rule.

### Color rules
- 60% background, 30% text/neutrals, **10% or less accent**.
- Accent is for one primary action, links and one highlight per screen. Not for decoration.
- Maximum 3 distinct hues on any page.
- Text contrast must meet WCAG AA (4.5:1 body, 3:1 large text).
- Charts and data views: use a restrained palette (the accent plus 2 to 3 neutrals or tints), never a rainbow.

---

## 3. Typography Rules

- Pair a **distinctive heading font** (serif, grotesque or slab) with a **plain, readable body font**.
- Suggested pairings (pick one and stay with it): Fraunces + DM Sans, Instrument Serif + Geist, Space Grotesk + Source Serif, Playfair Display + Work Sans, IBM Plex Serif + IBM Plex Sans.
- One very large heading per page (`--fs-hero` or `--fs-3xl`). Strong size contrast between heading levels.
- Body text: 16 to 18px, line-height 1.5 to 1.7, max line length 60 to 75 characters.
- Headings: tight line-height (1.05 to 1.2), slight negative letter-spacing on large sizes.
- Left-align text by default. Center only short, deliberate elements.
- Use weight and size for hierarchy, not color or decoration.
- Numbers in tables and dashboards: tabular figures (`font-variant-numeric: tabular-nums`).

---

## 4. Layout Rules

- Use a clear grid (12-column or a simple 2-column asymmetric split) with generous, consistent margins.
- **Vary section layouts.** No two consecutive sections may use the same structure. Mix: split text/image, full-bleed image, large pull-quote, simple list with rules between rows, table, timeline, single wide statement.
- Prefer **asymmetry** (for example 7/5 split, text offset to one side) over perfectly centered stacks.
- Use whitespace as a design element. Section padding from `--s-6` to `--s-7` on desktop.
- Separate content with thin lines (`--border`) instead of boxes and shadows.
- Maximum content width around 1200px; reading text around 680px.
- Not everything needs a container or card. Plain text on the background is fine.
- Every page needs one clear focal point and one primary action.

---

## 5. Components

| Element | Rule |
|---|---|
| Buttons | Rectangular with `--radius`, solid accent for primary, text link or outline for secondary. No gradients, no glow, no pill shape. One primary button per view. |
| Cards | Use only when content is truly card-like. Flat, 1px border, no shadow, no hover lift. |
| Inputs | Flat, 1px border, visible labels above the field (not placeholder-only), clear focus ring. |
| Navigation | Simple text links, left-aligned or split. No floating blurred pill navbars. |
| Tables | Thin row lines, no zebra stripes unless needed, right-align numbers. |
| Icons | Only when they carry meaning. One consistent line-icon set at 1.5px stroke. Never in colored circles. |
| Badges/tags | Small text with border or subtle fill, minimal use. |
| Footer | Practical: links, contact, credit. No giant gradient CTA banner. |

---

## 6. Imagery and Illustration

- Use real photos, screenshots of the actual product, charts built from real data, or simple hand-built SVG shapes.
- No generic AI-style 3D blobs, abstract gradient art or stock-photo handshake scenes.
- If no image is available, use typography or a flat solid-color block. Do not generate decorative filler.
- All images need `alt` text, explicit width/height and lazy loading below the fold.

---

## 7. Motion

- Subtle and purposeful only: 150 to 250ms ease-out transitions on hover, focus and state changes.
- No parallax, no floating or bobbing elements, no infinite looping animations, no animated gradients, no scroll-jacking.
- Respect `prefers-reduced-motion`.

---

## 8. Copywriting Rules

- Write like a person: short, specific, concrete. Say what the thing does in plain words.
- Headings state a fact or a point ("Smokers pay about 3 times more"), not a slogan.
- Use the real content the user supplies. If content is missing, insert clearly marked placeholders like `[Project title]`, never invented marketing text.
- Button labels are verbs: "View results", "Run prediction", "Download report".
- Prefer active voice. Avoid filler openings and closings.

---

## 9. Responsive and Accessibility

- Mobile first. Test at 375px, 768px and 1280px. No horizontal scrolling.
- Touch targets at least 44x44px.
- Semantic HTML: one `h1`, ordered headings, `nav`, `main`, `footer`, labeled forms.
- Keyboard navigable with visible focus states.
- Contrast ratios as stated in section 2.

---

## 10. Dashboards and Data UIs (for this project's results page, if built)

- Lead with the most important number or finding, large and plain.
- Charts: minimal gridlines, direct labels instead of heavy legends, no 3D, no gradients, consistent axis formatting.
- Use the accent color only to highlight the key series or value.
- Show real values from the model results. Never use fake placeholder numbers.
- Present metrics in a simple table (Model, R², MAE, Accuracy, Precision, Recall, F1) with right-aligned tabular numbers.

---

## 11. Process the Agent Must Follow

1. **Before coding:** restate the chosen palette, fonts and layout approach in 3 to 5 lines. Ask for or request a reference site/screenshot if none was provided.
2. Create `tokens.css` first, then build one section at a time.
3. After each section: open the page in the browser, take a screenshot at desktop and mobile widths, and review it against this file.
4. Write a short critique listing **3 things that still look generic or AI-made**, then fix them before moving on.
5. Do not add features, sections or effects that were not requested.

---

## 12. Final Self-Check (answer before declaring done)

- [ ] Any gradients, glows, blur panels or emoji icons? (must be none)
- [ ] Only the defined fonts and token colors used? No stray hex values?
- [ ] Do consecutive sections use different layouts?
- [ ] Is there a clear typographic hierarchy with one dominant heading?
- [ ] Is the accent color used sparingly (10% or less)?
- [ ] Any banned words, fake stats or lorem ipsum in the copy?
- [ ] Are cards, shadows and rounded corners used only where needed?
- [ ] Passes mobile at 375px with no overflow?
- [ ] Contrast and keyboard focus verified?
- [ ] Would a person looking at this guess a human designer made it?

