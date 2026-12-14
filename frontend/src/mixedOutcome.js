// A false mixed flag means "not confirmed", never "only one category is present".
export function mixedOutcome(result, demo = false) {
  if (!result) return null;
  if (demo || result.mock) return result.mixed_waste === true ? 'sample' : null;
  if (result.mode !== 'objects' && result.mode !== 'guided') return null;
  return result.mixed_waste === true ? 'confirmed' : 'unconfirmed';
}
