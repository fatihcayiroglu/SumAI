import js from '@eslint/js';
import globals from 'globals';

export default [
  // engine/ is the pinned Agent release; it is verified byte for byte, not edited here.
  {ignores: ['engine/**', 'dist/**', 'node_modules/**', 'data/**']},
  js.configs.recommended,
  {
    languageOptions: {ecmaVersion: 2024, sourceType: 'module'},
    linterOptions: {reportUnusedDisableDirectives: 'error'},
    rules: {
      eqeqeq: ['error', 'always', {null: 'ignore'}],
      'no-unused-vars': ['error', {argsIgnorePattern: '^_', varsIgnorePattern: '^_'}],
      'no-eval': 'error', 'no-implied-eval': 'error', 'no-new-func': 'error', 'prefer-const': 'error', 'no-var': 'error',
    },
  },
  {files: ['src/**', 'scripts/**', 'test/**', '*.mjs'], languageOptions: {globals: globals.node}},
  // Callbacks in these files run inside the page.
  {files: ['test/e2e/**'], languageOptions: {globals: globals.browser}},
  {files: ['server.js'], languageOptions: {sourceType: 'commonjs', globals: globals.node}},
  {
    files: ['public/js/**'],
    languageOptions: {globals: globals.browser},
    rules: {
      // Model output and stored titles are untrusted, so HTML strings never reach the page.
      'no-restricted-properties': ['error', ...['innerHTML', 'outerHTML', 'insertAdjacentHTML'].map(property => ({property, message: 'Build DOM nodes instead.'}))],
      'no-restricted-syntax': ['error', {selector: "AssignmentExpression[left.property.name='innerHTML']", message: 'Build DOM nodes instead.'}],
    },
  },
];
