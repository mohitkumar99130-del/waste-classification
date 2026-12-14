import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mixedOutcome } from '../src/mixedOutcome.js';

test('a rejected or empty frame is not a negative result', () => {
  assert.equal(mixedOutcome(null), null);
  assert.equal(mixedOutcome({ mode: 'objects', items: [], mixed_waste: false }), 'unconfirmed');
});

test('a partial detection cannot classify the whole pile', () => {
  assert.equal(mixedOutcome({ mode: 'objects', items: [{ category: 'Non-Biodegradable' }], mixed_waste: false }), 'unconfirmed');
  assert.equal(mixedOutcome({ mode: 'guided', mixed_waste: false }), 'unconfirmed');
});

test('only explicit mixed results are allowed to show the positive banner', () => {
  for (const mode of ['guided', 'objects']) {
    assert.equal(mixedOutcome({ mode, mixed_waste: true }), 'confirmed');
    assert.equal(mixedOutcome({ mode, mixed_waste: 'false' }), 'unconfirmed');
  }
  assert.equal(mixedOutcome({ mode: 'single', mixed_waste: true }), null);
});

test('a mock or illustrative result is never a real confirmation', () => {
  assert.equal(mixedOutcome({ mode: 'objects', mixed_waste: true, mock: true }), 'sample');
  assert.equal(mixedOutcome({ mixed_waste: true }, true), 'sample');
});
