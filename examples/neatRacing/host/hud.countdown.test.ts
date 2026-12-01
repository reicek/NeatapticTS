/**
 * @jest-environment jsdom
 */

/**
 * Contract tests for the Flappy-style 3-2-1-GO countdown.
 *
 * WHAT IS UNDER TEST: the countdown is ONE law with THREE observable
 * surfaces. The HUD overlay (`host/hud.ts`) paints the '3', '2', '1' and
 * 'GO' tokens and REMOVES the overlay from the document when the countdown
 * ends; the host per-frame sample site
 * (`browser-entry/browser-entry.ts`) HOLDS the sampled throttle at zero
 * until the countdown reaches GO; and the race-rules read model
 * (`physics/race-rules.ts`) publishes the clock both surfaces read
 * (`raceState.elapsedS`). The shared phase law itself lives in the pure
 * resolver `host/hud.countdown.ts`.
 *
 * THE RUNTIME-ONLY RULE: this suite NEVER imports `host/hud.countdown.ts`.
 * Every contract below probes the OBSERVABLE surfaces instead, so a
 * failure is always a NAMED RUNTIME failure - a wrong token, a wrong clock
 * source, a throttle released too early - and never an IMPORT ERROR or a
 * re-derivation of the phase law that would keep passing:
 *
 * - the HUD surface (`host/hud.ts`) - the DOM overlay that renders the
 *   labels and dismisses the overlay;
 * - the race-rules read model (`physics/race-rules.ts`) - the clock source
 *   (`raceState.elapsedS`);
 * - the host per-frame sample site (`browser-entry/browser-entry.ts`,
 *   `driveSimProtocolFrame`) - the throttle CONSUMER that hands ONE sample to
 *   EVERY catch-up tick of that frame.
 */

/**
 * The boot doubles of the PROVEN jsdom harness
 * (`browser-entry/browser-entry.test.ts`), re-based on this folder.
 *
 * Only the three seams the drive loop actually reaches are doubled:
 * the rendering context (the boot path acquires it), the renderer size
 * (the letterbox seam) and the simulation-worker session (the throttle
 * CONSUMER under test). The composer passes stay REAL: the composition
 * attempt is gated on `gl.createShader`, so the inert GL fixture simply
 * degrades to the inert composer and never touches them.
 */
jest.mock('../engine/context.service', () => ({
  ...jest.requireActual('../engine/context.service'),
  initRenderingContext: jest.fn(),
  runShaderWarmup: jest.fn(),
}));

jest.mock('../browser-entry/canvas-dimensions.utils', () => ({
  ...jest.requireActual('../browser-entry/canvas-dimensions.utils'),
  updateFullWindowRendererSize: jest.fn(),
}));

jest.mock('../workers/simulation-worker/simulation-worker', () => ({
  ...jest.requireActual('../workers/simulation-worker/simulation-worker'),
  createSimWorkerSession: jest.fn(),
}));

import { afterEach, beforeEach, describe, expect, it } from '@jest/globals';

import type { RenderingContextInitResult } from '../engine/context.service';
import {
  initRenderingContext,
  runShaderWarmup,
} from '../engine/context.service';
import type { CanvasDimensions } from '../browser-entry/canvas-dimensions.utils';
import { updateFullWindowRendererSize } from '../browser-entry/canvas-dimensions.utils';
import { createSimWorkerSession } from '../workers/simulation-worker/simulation-worker';
import type {
  NeatRacingSimWorkerRequest,
  NeatRacingSimWorkerResponse,
  NeatRacingSimWorkerSession,
} from '../workers/simulation-worker/simulation-worker';
import { createHud } from './hud';
import type { NeatRacingHud } from './hud';
import { createRaceRulesState } from '../physics/race-rules';
import { createInitialPhysicsCarState } from '../physics/physics.step.service';
import type {
  PhysicsCarState,
  PhysicsStepInput,
} from '../physics/physics.step.service';
// Side-effect import: evaluating the host entry registers
// `window.neatRacingStart` on the jsdom host.
import '../browser-entry/browser-entry';
import type {
  NeatRacingStart,
  NeatRacingStop,
} from '../browser-entry/browser-entry';

/** The reserved host-shell container the demo canvas mounts into. */
const HOST_OUTPUT_ID = 'neatracing-output';

/**
 * The reserved host-shell container the HUD + mode selector mount into
 * (spec section 10.2; the boot glue resolves-or-throws against it).
 */
const RESERVED_HUD_OUTPUT_ID = 'neatracing-hud-output';

/**
 * The countdown tokens the HUD surface publishes, in the published order
 * (3, then 2, then 1, then GO).
 */
const EXPECTED_COUNTDOWN_TOKENS: readonly string[] = ['3', '2', '1', 'GO'];

/** The countdown sweep step (s) - a fine grid over the 3-2-1-GO window. */
const COUNTDOWN_SWEEP_STEP_S = 0.25;

/** The countdown sweep horizon (s) - past every countdown phase. */
const COUNTDOWN_SWEEP_HORIZON_S = 20;

/** The frozen wall-clock reading (ms) - a Date.now()-driven clock cannot move. */
const FROZEN_NOW_MS = 1_700_000_000_000;

/** The FIRST probe's race clock (s) - inside the '3' phase. */
const FIRST_PROBE_ELAPSED_S = 0.1;

/**
 * The SECOND probe's race clock (s) - inside the GO phase.
 *
 * WHY 1.1 s AND NOT A PRE-GO READING: the countdown phases are three
 * [0, 0.3), two [0.3, 0.6), one [0.6, 0.9) and go [0.9, 2.1) of race
 * clock, so 1.1 s sits inside the GO phase. The two probes must land on
 * DIFFERENT sides of the countdown - 0.1 s publishes '3' while the throttle
 * is still held, 1.1 s publishes 'GO' while the throttle is released - so
 * the pair keeps discriminating between the counting phases and the GO
 * phase.
 */
const SECOND_PROBE_ELAPSED_S = 1.1;

/**
 * The race clock (s) at which the countdown reaches its GO phase.
 *
 * THE COUNTDOWN LAW: `host/hud.countdown.ts` counts three beats of 0.3 s,
 * so the GO phase opens at 0.9 s of race clock. The constant is LOCAL to
 * this lane: the contracts below classify the OBSERVED race clock
 * instead of re-deriving the phase, so a change to the shared law shows
 * up here as a changed OBSERVATION (never as a silent re-derivation
 * that would keep passing).
 */
const COUNTDOWN_GO_BOUNDARY_S = 0.9;

/**
 * The float tolerance (s) the GO-boundary classification carries.
 *
 * WHY THE TOLERANCE: the production countdown law opens its GO phase at
 * THREE beats of 0.3 s, and `3 * 0.3` is `0.8999999999999999` in IEEE-754
 * - ONE ULP BELOW the literal 0.9 s boundary. A STRICT `< 0.9` comparison
 * would therefore classify the very clock that OPENS the GO phase as
 * PRE-GO, so the boundary comparison carries this tolerance: a clock counts
 * as PRE-GO only when it is strictly BELOW the GO boundary minus the
 * tolerance. The tolerance is 1e-9 s - a billionth of a second, far below
 * the 0.1 s step of the sweep clock and far below the 0.3 s beat.
 */
const COUNTDOWN_BOUNDARY_TOLERANCE_S = 1e-9;

/**
 * The number of counting beats ('3', '2', '1') the held window must span.
 *
 * WHY THE FLOOR: the HOLD clause is only meaningful when the hold lasted
 * across MORE THAN ONE frame - a gate that held a single frame and then
 * released would satisfy a "the held samples are zero" check on its own -
 * so the contract pins the held window to at least one frame per counting
 * beat.
 */
const COUNTDOWN_COUNTING_BEAT_COUNT = 3;

/**
 * The race clock (s) at which the countdown is OVER (the 'done' phase).
 *
 * The GO phase holds for four beats (1.2 s), so the countdown ends - and
 * the overlay LEAVES THE DOCUMENT - at 2.1 s of race clock. The probe
 * reads a clock FAR past that boundary, so the 'done' phase can never be
 * reached by a rounding accident.
 */
const COUNTDOWN_DONE_ELAPSED_S = 5;

/**
 * The race-clock advance (s) the fake worker session applies on every
 * reply in the countdown-sweep probe.
 *
 * WHY 0.1 s: the sweep must visit EVERY countdown phase (a 0.3 s beat),
 * so the advance must stay well under one beat, and it must cross the
 * 0.9 s GO boundary inside a short probe.
 */
const COUNTDOWN_CLOCK_ADVANCE_S = 0.1;

/**
 * The number of driven frames the countdown-sweep probe releases.
 *
 * WHY 25 frames: at 0.1 s of race clock per reply the sweep carries the
 * clock past the '3', '2', '1' and GO phases AND past the end of the
 * countdown (2.1 s), so the probe observes the WHOLE window.
 */
const COUNTDOWN_SWEEP_DRIVE_FRAMES = 25;

/**
 * The race clock (s) the host boots with, BEFORE the first worker reply
 * rebinds it.
 *
 * WHY THE BOOT CLOCK IS PINNED: the countdown gate resolves its phase
 * from the host's OWN race clock, and the FIRST frame's sample is gated
 * by the clock the host booted with (`createRaceRulesState()` starts the
 * race clock at zero) - the first reply has not arrived yet.
 */
const BOOT_RACE_CLOCK_S = 0;

/** The PRE-GO race clock (s) the fake worker session publishes. */
const PRE_GO_ELAPSED_S = 0;

/** The POST-GO race clock (s) the fake worker session publishes. */
const POST_GO_ELAPSED_S = 5;

/** The frame timestamp step (ms) between the driven frames (60 Hz). */
const DRIVEN_FRAME_STEP_MS = 1000 / 60;

/** The first driven frame's timestamp (ms). */
const FIRST_FRAME_TIMESTAMP_MS = 0;

/** The rAF stub installed by the drive-loop harness (restored after each test). */
const ORIGINAL_REQUEST_ANIMATION_FRAME = window.requestAnimationFrame;

/** The cancel-rAF stub installed by the drive-loop harness (restored after each test). */
const ORIGINAL_CANCEL_ANIMATION_FRAME = window.cancelAnimationFrame;

/**
 * Normalises one element's text into a countdown token.
 *
 * A trailing '!' is stripped ('3!' -> '3') so the neon recipe's bang
 * spelling still reads as the token, and the comparison is
 * case-insensitive ('go!' -> 'GO'). A text that is NOT one of the four
 * countdown tokens yields null.
 *
 * @param text - The element text to normalise.
 * @returns The countdown token, or null when the text is not one.
 */
function toCountdownToken(text: string): string | null {
  const trimmed = text.trim();
  const withoutBang = trimmed.endsWith('!')
    ? trimmed.slice(0, trimmed.length - 1).trim()
    : trimmed;
  const upper = withoutBang.toUpperCase();
  return EXPECTED_COUNTDOWN_TOKENS.includes(upper) ? upper : null;
}

/**
 * Collects the DISTINCT countdown tokens the HUD surface publishes.
 *
 * The surface is walked in DOCUMENT ORDER (the container first, then its
 * descendants), so a NESTED wrapper that repeats the token
 * ('<div>3<span>3</span></div>') contributes the token ONCE - the
 * de-duplication keeps the FIRST-SEEN order.
 *
 * @param container - The HUD surface to walk.
 * @returns The distinct countdown tokens, in first-seen order.
 */
function collectCountdownTokens(container: HTMLElement): string[] {
  const tokens: string[] = [];
  const candidates: Element[] = [
    container,
    ...Array.from(container.querySelectorAll('*')),
  ];
  for (const candidate of candidates) {
    const token = toCountdownToken(candidate.textContent ?? '');
    if (token !== null && !tokens.includes(token)) {
      tokens.push(token);
    }
  }
  return tokens;
}

/**
 * Resolves the DOM element the HUD mounted its surface into.
 *
 * WHY THE RESERVED CONTAINER FIRST: the booted demo mounts the HUD into
 * the reserved `neatracing-hud-output` container inside the host output
 * container; the host output container is the FALLBACK for the case where
 * the reserved container was never created.
 *
 * @returns The HUD surface element, or null when neither container exists.
 */
function resolveHudSurfaceElement(): HTMLElement | null {
  return (
    document.getElementById(RESERVED_HUD_OUTPUT_ID) ??
    document.getElementById(HOST_OUTPUT_ID)
  );
}

/**
 * Merges per-frame token lists into the DISTINCT tokens, in FIRST-SEEN
 * order.
 *
 * WHY THE MERGE: the sweep collects the tokens painted on the HUD surface
 * after EVERY driven frame, and the contract asserts the WHOLE countdown
 * ran - so the per-frame lists must be flattened WITHOUT losing the order
 * the tokens were first seen in.
 *
 * @param tokenLists - The per-frame token lists, in drive order.
 * @returns The distinct tokens, in first-seen order.
 */
function mergeDistinctCountdownTokens(tokenLists: string[][]): string[] {
  const distinct: string[] = [];
  for (const tokens of tokenLists) {
    for (const token of tokens) {
      if (!distinct.includes(token)) {
        distinct.push(token);
      }
    }
  }
  return distinct;
}

/**
 * Sweeps the race clock over the countdown window and returns the DISTINCT
 * countdown tokens the HUD published, in FIRST-SEEN order.
 *
 * The clock is swept on a FINE grid, because the HUD REPAINTS its labels in
 * place: a token is observable in the DOM only while the clock sits inside
 * that token's phase, so the sweep must visit every phase.
 *
 * @param hud - The HUD surface under test.
 * @returns The distinct countdown tokens, in first-seen order.
 */
function sweepCountdownTokens(hud: NeatRacingHud): string[] {
  const observed: string[] = [];
  for (
    let elapsedS = 0;
    elapsedS <= COUNTDOWN_SWEEP_HORIZON_S;
    elapsedS += COUNTDOWN_SWEEP_STEP_S
  ) {
    hud.update({
      speedUnitsPerS: 0,
      raceState: { ...createRaceRulesState(), elapsedS },
    });
    for (const token of collectCountdownTokens(hud.container)) {
      if (!observed.includes(token)) {
        observed.push(token);
      }
    }
  }
  return observed;
}

/**
 * Resolves the reserved HOST output container the HUD mounts into.
 *
 * WHY THE HOST CONTAINER AND NOT THE HUD SURFACE: the countdown overlay is
 * mounted BESIDE the painted readout wrapper (never inside it), so the
 * overlay search must reach the whole host container - and the search must
 * never reach the page body.
 *
 * @returns The host container element, or null when it is missing.
 */
function findHostOutputContainer(): HTMLElement | null {
  return document.getElementById(HOST_OUTPUT_ID);
}

/**
 * Finds the countdown OVERLAY element itself (never one of its
 * ancestors).
 *
 * WHY THE DEEPEST MATCH: the overlay is the element that CARRIES the
 * countdown token; an ancestor that merely REPEATS the token (a parent
 * whose text is the concatenation of its children) is not the overlay.
 * The search root is the host container, so the overlay is found whether
 * it is nested inside the HUD surface or mounted beside it.
 *
 * @param container - The search root (the host output container).
 * @param token - The countdown token to look for (e.g. `'3'`).
 * @returns The overlay element, or null when no element carries the
 *   token.
 */
function findCountdownOverlayElement(
  container: HTMLElement | null,
  token: string,
): HTMLElement | null {
  if (container === null) {
    return null;
  }
  let overlay: HTMLElement | null = null;
  const descendants = Array.from(
    container.querySelectorAll<HTMLElement>('*'),
  );
  for (const candidate of descendants) {
    if ((candidate.textContent ?? '').trim() !== token) {
      continue;
    }
    // The DEEPEST match wins: `querySelectorAll` walks in DOCUMENT order
    // (an ancestor before its descendants), so a candidate INSIDE the
    // current match is the more precise overlay.
    if (overlay === null || overlay.contains(candidate)) {
      overlay = candidate;
    }
  }
  return overlay;
}

/**
 * The character budget of the text preview a surface descriptor carries.
 *
 * WHY BOUNDED: the descriptor is a FAILURE MESSAGE, so the preview must
 * name the offending surface without dumping the whole readout box into
 * the test output.
 */
const SURFACE_TEXT_PREVIEW_CHARS = 24;

/**
 * Describes one DOM element in a short, human-readable form.
 *
 * WHY THE TEXT PREVIEW: a bare `div` names NO surface - the countdown
 * failure must name the HUD READOUT BOX the start token was painted
 * under, so the descriptor carries a bounded preview of the element's own
 * text beside its tag and class.
 *
 * @param element - The element to describe.
 * @returns The element's tag, class and a bounded text preview (e.g.
 *   `'div "0 km/hLap 1/200:00.1Tr..."'`).
 */
function describeSurfaceElement(element: HTMLElement): string {
  const tag = element.tagName.toLowerCase();
  const className = element.className.trim();
  const descriptor = className === '' ? tag : `${tag}.${className}`;
  const ownText = (element.textContent ?? '').replace(/\s+/g, ' ').trim();
  if (ownText === '') {
    return descriptor;
  }
  const preview =
    ownText.length > SURFACE_TEXT_PREVIEW_CHARS
      ? `${ownText.slice(0, SURFACE_TEXT_PREVIEW_CHARS)}...`
      : ownText;
  return `${descriptor} "${preview}"`;
}

/**
 * Reads the element's OWN inline background paint.
 *
 * @param element - The element to read.
 * @returns The painted background, or an empty string when the element
 *   paints no background of its own (or paints it fully transparent).
 */
function readBackgroundPaint(element: HTMLElement): string {
  const paints = [element.style.backgroundColor, element.style.background];
  for (const paint of paints) {
    const value = paint.trim();
    if (value !== '' && value !== 'transparent') {
      return value;
    }
  }
  return '';
}

/**
 * Collects the BACKDROPPED ancestors between the countdown overlay and
 * the HOST container.
 *
 * WHY THE SCOPED WALK: the countdown overlay must read over the LIVE
 * SCENE, so only the ancestors INSIDE the host container can paint a
 * backdrop under it. The walk starts at the overlay's own parent element
 * and stops as soon as an ancestor falls OUTSIDE the host container, so the
 * host page's own body background is never counted (and a re-parented
 * overlay - whose ancestors live OUTSIDE the host container - paints no
 * backdrop under it either).
 *
 * @param surface - The HOST container the HUD surface is mounted into
 *   (`hud.container`): the element that owns BOTH the painted readout
 *   wrapper AND the countdown overlay, so it is the walk's boundary - NOT
 *   the painted readout wrapper itself. The container's own paint is
 *   inspected too (the overlay is mounted inside it), while everything
 *   above it is out of scope.
 * @param overlay - The countdown overlay element.
 * @returns One readable descriptor per painted ancestor.
 */
function collectPaintedBackdropAncestors(
  surface: HTMLElement,
  overlay: HTMLElement | null,
): string[] {
  if (overlay === null) {
    return [];
  }
  const painted: string[] = [];
  let ancestor: HTMLElement | null = overlay.parentElement;
  while (ancestor !== null && surface.contains(ancestor)) {
    const paint = readBackgroundPaint(ancestor);
    if (paint !== '') {
      painted.push(`${describeSurfaceElement(ancestor)} background=${paint}`);
    }
    ancestor = ancestor.parentElement;
  }
  return painted;
}

/**
 * Reads the countdown overlay's DISMISSAL state.
 *
 * @param overlay - The countdown overlay element.
 * @returns `'dismissed'` when the overlay left the document or is hidden,
 *   `'mounted-and-visible'` while it is still on screen, and
 *   `'not-found'` when no overlay was captured at all.
 */
function readDismissalState(overlay: HTMLElement | null): string {
  if (overlay === null) {
    return 'not-found';
  }
  if (!overlay.isConnected) {
    return 'dismissed';
  }
  const style = overlay.style;
  if (style.display === 'none' || style.visibility === 'hidden') {
    return 'dismissed';
  }
  if (style.opacity.trim() === '0') {
    return 'dismissed';
  }
  if (overlay.hasAttribute('hidden')) {
    return 'dismissed';
  }
  return 'mounted-and-visible';
}

/**
 * Creates the inert WebGL2 context double the boot path acquires.
 *
 * Inert on purpose: the double only has to survive being handed to the
 * (mocked) warmup, and the composer composition attempt is gated on
 * `gl.createShader`, which this fixture deliberately does NOT provide.
 */
function createMockWebGl2(): WebGL2RenderingContext {
  const gl = {
    clear: (): void => undefined,
    clearColor: (): void => undefined,
    drawArrays: (): void => undefined,
    viewport: (): void => undefined,
  };
  return gl as unknown as WebGL2RenderingContext;
}

/** The live-branch init double: `ok: true` with a stable inert gl. */
function createLiveInitResultFixture(): RenderingContextInitResult {
  return {
    ok: true,
    gl: createMockWebGl2(),
    isContextLost: (): boolean => false,
  };
}

/** Standard 1280x720 backing-store size-double result. */
function createMockRendererSizeUpdate(): CanvasDimensions {
  return { width: 1280, height: 720 };
}

/**
 * The car-0 state the fake worker session publishes in every reply.
 *
 * The tick is deliberately NOT a multiple of the host's adaptation cadence
 * (4), so the fake reply never drives the adaptation engine.
 */
function createFakeCarState(): PhysicsCarState {
  return {
    ...createInitialPhysicsCarState(),
    tick: 1,
  };
}

/**
 * Returns the boot function installed by the host entry.
 *
 * @throws When the host entry has not registered `window.neatRacingStart`.
 */
function getBootStart(): NeatRacingStart {
  const start = window.neatRacingStart;
  if (typeof start !== 'function') {
    throw new Error('neatRacingStart was not registered on window');
  }
  return start;
}

describe('the Neat Racing 3-2-1-GO countdown (RED-S27-3, AC-106)', () => {
  describe('the HUD countdown surface (host/hud.ts)', () => {
    /** The REAL HUD surface under test (mounted per test). */
    let hud: NeatRacingHud;
    /** Restores the frozen wall clock after the clock-source probe. */
    let restoreDateNow: (() => void) | null;

    beforeEach(() => {
      restoreDateNow = null;
      // The HUD resolves-or-throws against its container, so the reserved
      // host container is mounted first.
      document.body.innerHTML = `<div id="${HOST_OUTPUT_ID}"></div>`;
      hud = createHud(HOST_OUTPUT_ID);
    });

    afterEach(() => {
      restoreDateNow?.();
      restoreDateNow = null;
    });

    it('publishes the countdown phase on the HUD surface', () => {
      // Act: sweep the race clock over the countdown window and collect the
      // DISTINCT countdown tokens the HUD published.
      const observed = sweepCountdownTokens(hud);

      // Assert
      expect(observed).toEqual(EXPECTED_COUNTDOWN_TOKENS);
    });

    it('reads the countdown clock from raceState.elapsedS and never from Date.now()', () => {
      // Arrange: the WALL CLOCK is frozen, so a Date.now()-driven countdown
      // could never advance between the two probes.
      const dateNowSpy = jest.spyOn(Date, 'now').mockReturnValue(FROZEN_NOW_MS);
      restoreDateNow = (): void => {
        dateNowSpy.mockRestore();
      };

      // Act: the SAME HUD, TWO DIFFERENT race-clock values.
      hud.update({
        speedUnitsPerS: 0,
        raceState: {
          ...createRaceRulesState(),
          elapsedS: FIRST_PROBE_ELAPSED_S,
        },
      });
      const firstTokens = collectCountdownTokens(hud.container);
      hud.update({
        speedUnitsPerS: 0,
        raceState: {
          ...createRaceRulesState(),
          elapsedS: SECOND_PROBE_ELAPSED_S,
        },
      });
      const secondTokens = collectCountdownTokens(hud.container);

      // Assert: the published tokens must follow the RACE clock, so the two
      // race-clock values must publish two DIFFERENT countdown phases.
      expect(firstTokens).not.toEqual(secondTokens);
    });
  });

  describe('the HOLD-until-GO throttle gate (browser-entry/browser-entry.ts)', () => {
    /** Every frame sample the host handed to the worker, in drive order. */
    let capturedFrameSamples: Array<PhysicsStepInput | undefined>;
    /** The race clock the fake worker session publishes in its next reply. */
    let publishedElapsedS: number;
    /**
     * The race-clock advance (s) the fake worker session applies PER REPLY.
     *
     * WHY 0 BY DEFAULT: with the advance at zero the fake session publishes
     * the SAME clock it published before, so the pre-existing contracts
     * keep their exact behaviour; the advancing sweep sets it explicitly.
     */
    let publishedClockAdvanceS: number;
    /** The race clock published by EVERY reply, in reply order. */
    let publishedReplyClocksS: number[];
    /** The rAF callbacks the host loop scheduled (driven MANUALLY). */
    let scheduledRafCallbacks: FrameRequestCallback[];
    /** The stop handle of the booted demo (torn down after the test). */
    let stopDemo: NeatRacingStop | null;

    beforeEach(() => {
      jest.resetAllMocks();

      // The live-branch doubles: the boot path sees a WebGL2 context and a
      // fixed 1280x720 letterbox result regardless of the jsdom host.
      jest
        .mocked(initRenderingContext)
        .mockReturnValue(createLiveInitResultFixture());
      jest.mocked(runShaderWarmup).mockReturnValue({
        warmedProgramCount: 0,
        offscreenDrawCount: 0,
      });
      jest
        .mocked(updateFullWindowRendererSize)
        .mockReturnValue(createMockRendererSizeUpdate());

      capturedFrameSamples = [];
      publishedElapsedS = PRE_GO_ELAPSED_S;
      publishedClockAdvanceS = 0;
      publishedReplyClocksS = [];

      /**
       * The fake simulation-worker session: it answers the boot's `init`
       * request with silence and every `frame` request with ONE `frames`
       * reply that carries car 0 and the test-controlled race clock. The
       * frame sample is CAPTURED, so the throttle the host published is
       * observable.
       *
       * WHY THE CLOCK ADVANCES: the reply publishes
       * `publishedElapsedS + publishedClockAdvanceS` and then KEEPS that
       * value, so the race clock advances by the configured step PER REPLY.
       * With the advance at zero this is byte-for-byte the previous
       * behaviour (the clock is republished unchanged).
       */
      jest
        .mocked(createSimWorkerSession)
        .mockImplementation((): NeatRacingSimWorkerSession => ({
          handleRequest: (
            request: NeatRacingSimWorkerRequest,
          ): NeatRacingSimWorkerResponse[] => {
            if (request.type !== 'frame') {
              return [];
            }
            capturedFrameSamples.push(request.payload.sample);
            const elapsedS = publishedElapsedS + publishedClockAdvanceS;
            publishedElapsedS = elapsedS;
            publishedReplyClocksS.push(elapsedS);
            return [
              {
                type: 'frames',
                payload: {
                  fromTick: 0,
                  toTick: 0,
                  cars: [createFakeCarState()],
                  rules: {
                    ...createRaceRulesState(),
                    elapsedS,
                  },
                },
              },
            ];
          },
          snapshot: {
            phase: 'running',
            tick: 0,
            cars: [],
            rules: createRaceRulesState(),
            lapLinePrevSide: null,
          },
        }));

      // Replace the jsdom RAF implementation with a capturing stub so the
      // host loop's frames are driven manually instead of by timers.
      scheduledRafCallbacks = [];
      window.requestAnimationFrame = (
        callback: FrameRequestCallback,
      ): number => {
        scheduledRafCallbacks.push(callback);
        return scheduledRafCallbacks.length;
      };

      stopDemo = null;

      // The host shell: the canvas container plus the reserved HUD container
      // the boot glue mounts the HUD + mode selector into.
      document.body.innerHTML = `<div id="${HOST_OUTPUT_ID}"><div id="${RESERVED_HUD_OUTPUT_ID}"></div></div>`;
    });

    afterEach(() => {
      stopDemo?.();
      stopDemo = null;
      window.requestAnimationFrame = ORIGINAL_REQUEST_ANIMATION_FRAME;
      window.cancelAnimationFrame = ORIGINAL_CANCEL_ANIMATION_FRAME;
    });

    /**
     * Drives `frameCount` host frames by invoking the captured rAF callbacks
     * in order (the host re-schedules itself after every frame).
     *
     * @param frameCount - The number of frames to drive.
     * @param onFrame - Optional observer invoked AFTER each frame, with the
     *   driven frame index.
     */
    function driveFrames(
      frameCount: number,
      onFrame?: (frameIndex: number) => void,
    ): void {
      for (let frame = 0; frame < frameCount; frame += 1) {
        const callback = scheduledRafCallbacks.at(frame);
        if (callback === undefined) {
          throw new Error(
            `the host scheduled no rAF callback for frame ${frame}`,
          );
        }
        callback(FIRST_FRAME_TIMESTAMP_MS + frame * DRIVEN_FRAME_STEP_MS);
        onFrame?.(frame);
      }
    }

    /**
     * Resolves the race clock the countdown gate read for the sample of the
     * given frame.
     *
     * WHY THE ONE-REPLY LAG: inside a frame the host computes the sample
     * from the PREVIOUS reply's clock - the rules are rebound only AFTER
     * the reply arrives - so the sample of frame `i` is gated by the clock
     * published by reply `i - 1`, and the FIRST frame (no reply yet) is
     * gated by the clock the host booted with.
     *
     * @param frameIndex - The zero-based index of the driven frame.
     * @returns The race clock (s) the gate resolved for that frame.
     */
    function resolveGateClockS(frameIndex: number): number {
      if (frameIndex === 0) {
        return BOOT_RACE_CLOCK_S;
      }
      return publishedReplyClocksS[frameIndex - 1] ?? BOOT_RACE_CLOCK_S;
    }

    it('holds the sampled throttle at zero until the countdown reaches GO', () => {
      // Arrange: the demo boots against the fake worker session, and the UP
      // key is held down for the whole probe.
      stopDemo = getBootStart()(HOST_OUTPUT_ID);
      window.dispatchEvent(
        new KeyboardEvent('keydown', { code: 'ArrowUp', cancelable: true }),
      );

      // Act 1: ONE frame while the worker publishes a PRE-GO race clock.
      publishedElapsedS = PRE_GO_ELAPSED_S;
      driveFrames(1);

      // Act 2: the worker publishes a POST-GO race clock. The host rebinds
      // the rules from the reply, so the first of the two frames carries the
      // POST-GO clock into the host's OWN rules copy and the second one
      // releases the throttle on it.
      publishedElapsedS = POST_GO_ELAPSED_S;
      driveFrames(2);

      const preGoThrottle = capturedFrameSamples.at(0)?.throttle;
      const postGoThrottle = capturedFrameSamples.at(-1)?.throttle;

      // Assert: the NON-VACUITY guard comes FIRST (the hold must NOT last
      // forever - a gate that never releases would satisfy the hold clause
      // alone), then the discriminating HOLD clause.
      expect(postGoThrottle).toBe(1);
      expect(preGoThrottle).toBe(0);
    });

    it('holds the human throttle through the countdown and releases it to the worker handoff at GO', () => {
      // Arrange: the demo boots against the fake worker session, the UP key
      // is held for the whole sweep, and the fake worker session ADVANCES
      // the published race clock by 0.1 s per reply.
      stopDemo = getBootStart()(HOST_OUTPUT_ID);
      window.dispatchEvent(
        new KeyboardEvent('keydown', { code: 'ArrowUp', cancelable: true }),
      );
      publishedClockAdvanceS = COUNTDOWN_CLOCK_ADVANCE_S;
      const hudSurface = resolveHudSurfaceElement();

      // Act: drive the sweep frames and, after EVERY frame, collect the
      // countdown tokens painted on the HUD surface.
      const paintedTokensPerFrame: string[][] = [];
      driveFrames(COUNTDOWN_SWEEP_DRIVE_FRAMES, () => {
        paintedTokensPerFrame.push(
          hudSurface === null ? [] : collectCountdownTokens(hudSurface),
        );
      });

      // The clock the GATE read for every driven frame: the sample of frame
      // `i` is gated by the clock published by reply `i - 1` (the host
      // rebinds the rules only AFTER the reply arrives), and the FIRST
      // frame - no reply yet - is gated by the clock the host booted with.
      const gateClocksS = paintedTokensPerFrame.map((_, frameIndex) =>
        resolveGateClockS(frameIndex),
      );
      const countingWindowThrottles: number[] = [];
      const releasedThrottles: number[] = [];
      let firstReleasedGateClockS: number | undefined;
      for (let frame = 0; frame < capturedFrameSamples.length; frame += 1) {
        const throttle = capturedFrameSamples[frame]?.throttle ?? Number.NaN;
        const gateClockS = gateClocksS[frame] ?? BOOT_RACE_CLOCK_S;
        // The clock is PRE-GO while it sits strictly BELOW the GO boundary
        // (minus the boundary tolerance that carries the float
        // representation of the production law's third beat).
        if (
          gateClockS < COUNTDOWN_GO_BOUNDARY_S - COUNTDOWN_BOUNDARY_TOLERANCE_S
        ) {
          countingWindowThrottles.push(throttle);
        } else {
          releasedThrottles.push(throttle);
          firstReleasedGateClockS ??= gateClockS;
        }
      }

      // Assert 1: the countdown REALLY ran over the driven frames - the
      // distinct painted tokens are exactly '3', '2', '1' and 'GO'. This
      // clause is also what makes the two throttle clauses non-vacuous: the
      // GO paint proves the clock crossed the boundary.
      expect(mergeDistinctCountdownTokens(paintedTokensPerFrame)).toEqual(
        EXPECTED_COUNTDOWN_TOKENS,
      );

      // Assert 2: every sample gated INSIDE the counting window rode the
      // request with a ZERO throttle - and the FIRST sample (gated by the
      // boot clock, so always inside the counting window) plus the beat
      // floor prove the window was really exercised.
      expect({
        firstSampleThrottle: capturedFrameSamples.at(0)?.throttle,
        countingWindowSpannedTheCountingBeats:
          countingWindowThrottles.length >= COUNTDOWN_COUNTING_BEAT_COUNT,
        countingWindowThrottles,
      }).toEqual({
        firstSampleThrottle: 0,
        countingWindowSpannedTheCountingBeats: true,
        countingWindowThrottles: countingWindowThrottles.map(() => 0),
      });

      // Assert 3: every sample gated AFTER the GO boundary reached the
      // worker handoff with the FULL throttle, the LAST driven sample
      // (gated by a clock far past GO) proves the gate really released, and
      // the FIRST released sample proves the release happened AT the GO
      // boundary (not later, and not never).
      expect({
        lastSampleThrottle: capturedFrameSamples.at(-1)?.throttle,
        releasedThrottles,
        firstReleasedGateClockAtGoBoundary:
          firstReleasedGateClockS === undefined
            ? false
            : Math.abs(firstReleasedGateClockS - COUNTDOWN_GO_BOUNDARY_S) <=
              COUNTDOWN_BOUNDARY_TOLERANCE_S,
      }).toEqual({
        lastSampleThrottle: 1,
        releasedThrottles: releasedThrottles.map(() => 1),
        firstReleasedGateClockAtGoBoundary: true,
      });
    });
  });

  /**
   * The COUNTDOWN OVERLAY contracts: the overlay reads over the LIVE
   * scene, and it is GONE once the countdown ends.
   *
   * THE TWO LAWS: the 96 px start token must read over the live scene (NO
   * painted backdrop between it and the scene), and the countdown must
   * LEAVE THE DOCUMENT when it ends - the 'done' phase publishes the empty
   * token, and the HUD's apply step REMOVES the mounted overlay instead of
   * blanking its text (a blanked overlay would stay mounted and visible
   * over the track long after the countdown is over).
   *
   * WHY THE OVERLAY IS FOUND THROUGH THE HOST CONTAINER: the overlay is
   * mounted BESIDE the painted readout wrapper (never inside it), so the
   * search reaches the whole host container and the backdrop walk is
   * scoped to that host container alone.
   */
  describe('the countdown overlay repair (P5-S27A-red, AC-106-R1/R2)', () => {
    /** The REAL HUD surface under test (mounted per test). */
    let hud: NeatRacingHud;

    beforeEach(() => {
      // The HUD resolves-or-throws against its container, so the reserved
      // host container is mounted first.
      document.body.innerHTML = `<div id="${HOST_OUTPUT_ID}"></div>`;
      hud = createHud(HOST_OUTPUT_ID);
    });

    it('paints the countdown overlay over the live scene without an opaque backdrop', () => {
      // Arrange: the 'three' phase paints the '3' token.
      hud.update({
        speedUnitsPerS: 0,
        raceState: {
          ...createRaceRulesState(),
          elapsedS: FIRST_PROBE_ELAPSED_S,
        },
      });

      // Act: the overlay ELEMENT itself (never an ancestor of it).
      const overlay = findCountdownOverlayElement(
        findHostOutputContainer(),
        '3',
      );

      // Assert: the overlay paints NO background of its own, and NO
      // ancestor between the overlay and the HUD surface paints a
      // backdrop (the readout wrapper's dark box must never sit under
      // the start token).
      expect(overlay).not.toBeNull();
      expect(overlay?.style.backgroundColor ?? '').toBe('');
      expect(
        collectPaintedBackdropAncestors(hud.container, overlay),
      ).toEqual([]);
    });

    it('dismisses the countdown overlay when the countdown ends', () => {
      // Arrange: the 'three' phase paints the '3' token.
      hud.update({
        speedUnitsPerS: 0,
        raceState: {
          ...createRaceRulesState(),
          elapsedS: FIRST_PROBE_ELAPSED_S,
        },
      });
      const overlay = findCountdownOverlayElement(
        findHostOutputContainer(),
        '3',
      );

      // Act: the 'done' phase ends the countdown.
      hud.update({
        speedUnitsPerS: 0,
        raceState: {
          ...createRaceRulesState(),
          elapsedS: COUNTDOWN_DONE_ELAPSED_S,
        },
      });

      // Assert: the captured overlay is GONE (removed from the document
      // or hidden), and the HUD surface carries no countdown token any
      // more.
      expect(overlay).not.toBeNull();
      expect(readDismissalState(overlay)).toBe('dismissed');
      expect(collectCountdownTokens(hud.container)).toEqual([]);
    });
  });
});
