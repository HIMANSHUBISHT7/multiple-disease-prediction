// The same logic as model.py. test_model.py checks that both give the same numbers.
(function (root) {
  function check(spec, values) {
    const clean = {}, problems = [];
    for (const field of spec.fields) {
      const { key, label } = field, raw = values[key];
      clean[key] = null;
      if (raw === undefined || raw === null || raw === '') {
        if (!field.optional) problems.push(`${label}: needed`);
        continue;
      }
      const value = Number(raw);
      if (field.options) {
        if (!field.options.some(([, v]) => v === value)) { problems.push(`${label}: not one of the choices`); continue; }
      } else if (!(value >= field.min && value <= field.max)) { // also rejects NaN
        problems.push(`${label}: must be from ${field.min} to ${field.max}`);
        continue;
      }
      clean[key] = value;
    }
    if (problems.length) throw new Error(problems.join('; '));
    return clean;
  }

  function predict(spec, values) {
    const clean = check(spec, values);
    const variant = spec.basicDrops.some((k) => clean[k] === null) ? 'basic' : 'full';
    const model = spec[variant];
    let score = model.intercept;
    const factors = [], assumed = [];
    for (const term of model.terms) {
      let x = clean[term.key], part, effect;
      const missing = x === null;
      if (missing) { x = term.fill; assumed.push(term.key); }
      if (term.levels) {
        const i = term.levels.indexOf(x);
        part = i < 0 ? 0 : term.weights[i];
        effect = part - term.average;
      } else {
        part = effect = (term.coef * (x - term.mean)) / term.scale;
      }
      score += part;
      if (!missing) factors.push([term.key, effect]);
    }
    const probability = 1 / (1 + Math.exp(-score));
    return {
      probability,
      flagged: probability >= model.threshold,
      threshold: model.threshold,
      variant,
      factors: factors.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])), // compared with the average study patient
      assumed,
      unusual: Object.entries(spec.seen)
        .filter(([k, [low, high]]) => clean[k] !== null && !(clean[k] >= low && clean[k] <= high))
        .map(([k]) => k),
    };
  }

  if (typeof module !== 'undefined') module.exports = { predict };
  else root.predict = predict;
})(this);
