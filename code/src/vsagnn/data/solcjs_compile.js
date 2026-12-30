// Fallback compiler driver: runs the JavaScript (emscripten) build of solc from npm.
// Usage: node solcjs_compile.js <path-to-solc-package> < standard-input.json > output.json
const path = process.argv[2];
let input = '';
process.stdin.on('data', d => input += d);
process.stdin.on('end', () => {
  const s = require(path);
  let out;
  if (typeof s.compileStandardWrapper === 'function') out = s.compileStandardWrapper(input); // 0.4.11 - 0.5.x
  else out = s.compile(input);                                                                // 0.5+ (standard JSON)
  process.stdout.write(out);
});
