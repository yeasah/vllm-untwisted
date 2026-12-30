// Leaving a page with something unsaved on it: asked first. The page sets a guard; the shell
// asks it before following a hash change, and puts the address back when it is held -- the
// page then asks, and goes on with `leave` once answered.

/** Asked of a hash change from `from` to `to`: true holds it, the guard taking it from there. */
type Guard = (to: string, from: string) => boolean;

let guard: Guard | null = null;
let passing: string | null = null;

export function guardLeaving(g: Guard | null) {
  guard = g;
}

/** Whether a hash change is held, rather than followed. */
export function held(to: string, from: string): boolean {
  if (passing !== null && passing === to) {
    passing = null;
    return false;
  }
  return !!guard && guard(to, from);
}

/** Go on to `to`, past the guard: what was unsaved has been saved, or let go. */
export function leave(to: string) {
  if (window.location.hash === to) return;
  passing = to;
  window.location.hash = to;
}
