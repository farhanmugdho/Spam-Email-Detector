/* Spam Email Detector - TensorFlow.js browser inference
   Uses the exact weights exported from the Python Keras LSTM model. */
(function (root) {
  'use strict';

  var PUNCTUATION = /[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~]/g;
  var MODEL_DIR = './model';

  function cleanText(text, stopwords) {
    var stopSet = stopwords instanceof Set ? stopwords : new Set(stopwords || []);
    return String(text || '')
      .replace('Subject', '')
      .replace(PUNCTUATION, '')
      .toLowerCase()
      .split(/\s+/)
      .filter(function (w) { return w.length > 0 && !stopSet.has(w); })
      .join(' ');
  }

  function encode(text, tokenizer) {
    var cleaned = cleanText(text, tokenizer.stopwords);
    var wordIndex = tokenizer.word_index;
    var seq = [];
    var words = cleaned.split(/\s+/).filter(Boolean);
    for (var i = 0; i < words.length && seq.length < tokenizer.max_len; i++) {
      var id = wordIndex[words[i]];
      if (id !== undefined) seq.push(id);
    }
    while (seq.length < tokenizer.max_len) seq.push(0);
    return Int32Array.from(seq);
  }

  async function loadBin(name) {
    var res = await fetch(MODEL_DIR + '/' + name + '.bin');
    if (!res.ok) throw new Error('Could not load ' + name + '.bin');
    return new Float32Array(await res.arrayBuffer());
  }

  async function loadModel() {
    var tf = root.tf;
    if (!tf) throw new Error('TensorFlow.js not loaded');

    var metaRes = await fetch(MODEL_DIR + '/meta.json');
    var tokRes = await fetch('./tokenizer.json');
    if (!metaRes.ok || !tokRes.ok) throw new Error('Could not load model metadata/tokenizer');
    var meta = await metaRes.json();
    var tokenizer = await tokRes.json();

    var names = [
      'embedding', 'lstm_kernel', 'lstm_recurrent', 'lstm_bias',
      'dense1_kernel', 'dense1_bias', 'dense2_kernel', 'dense2_bias'
    ];
    var data = {};
    await Promise.all(names.map(async function (n) { data[n] = await loadBin(n); }));

    var s = meta.shapes;
    var weights = [
      tf.tensor2d(data.embedding, s.embedding),
      tf.tensor2d(data.lstm_kernel, s.lstm_kernel),
      tf.tensor2d(data.lstm_recurrent, s.lstm_recurrent),
      tf.tensor1d(data.lstm_bias),
      tf.tensor2d(data.dense1_kernel, s.dense1_kernel),
      tf.tensor1d(data.dense1_bias),
      tf.tensor2d(data.dense2_kernel, s.dense2_kernel),
      tf.tensor1d(data.dense2_bias)
    ];

    var model = tf.sequential();
    model.add(tf.layers.embedding({
      inputShape: [meta.max_len],
      inputDim: meta.vocab_size,
      outputDim: meta.output_dim
    }));
    model.add(tf.layers.lstm({ units: meta.lstm_units }));
    model.add(tf.layers.dense({ units: meta.dense1_units, activation: 'relu' }));
    model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));
    model.setWeights(weights);
    model.compile({ optimizer: 'adam', loss: 'binaryCrossentropy', metrics: ['accuracy'] });

    return { model: model, tokenizer: tokenizer, meta: meta };
  }

  function predict(bundle, text) {
    var tf = root.tf;
    var encoded = encode(text, bundle.tokenizer);
    var input = tf.tensor2d(encoded, [1, bundle.meta.max_len], 'int32');
    var prob = bundle.model.predict(input).dataSync()[0];
    input.dispose();
    return {
      label: prob >= 0.5 ? 'SPAM' : 'HAM',
      spamProb: prob,
      hamProb: 1 - prob,
      clean: cleanText(text, bundle.tokenizer.stopwords),
      tokens: encoded.filter(function (x) { return x !== 0; }).length
    };
  }

  var api = { cleanText: cleanText, encode: encode, loadModel: loadModel, predict: predict };
  root.SpamDetector = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;

  // ---------- UI ----------
  if (typeof document !== 'undefined') {
    document.addEventListener('DOMContentLoaded', function () {
      var input = document.getElementById('emailInput');
      var btn = document.getElementById('analyzeBtn');
      var status = document.getElementById('status');
      var result = document.getElementById('result');
      var placeholder = document.getElementById('placeholder');
      var badge = document.getElementById('resultBadge');
      var spamPct = document.getElementById('spamPct');
      var hamPct = document.getElementById('hamPct');
      var barSpam = document.getElementById('barSpam');
      var barHam = document.getElementById('barHam');
      var cleanPreview = document.getElementById('cleanPreview');
      var tokenInfo = document.getElementById('tokenInfo');
      var bundle = null;
      var loading = null;

      function setStatus(msg, isError) {
        status.textContent = msg;
        status.className = 'status' + (isError ? ' error' : '');
      }

      function ensureModel() {
        if (bundle) return Promise.resolve(bundle);
        if (loading) return loading;
        setStatus('Loading TensorFlow model (~5 MB)...');
        loading = root.SpamDetector.loadModel().then(function (b) {
          bundle = b;
          setStatus('Model ready — ' + b.meta.vocab_size.toLocaleString() + ' words in vocabulary.');
          btn.disabled = false;
          return b;
        }).catch(function (err) {
          loading = null;
          setStatus('Failed to load model: ' + err.message, true);
          throw err;
        });
        return loading;
      }

      function showResult(r) {
        result.classList.remove('hidden');
        if (placeholder) placeholder.classList.add('hidden');
        badge.textContent = r.label;
        badge.className = 'badge ' + (r.label === 'SPAM' ? 'spam' : 'ham');
        var s = (r.spamProb * 100).toFixed(1);
        var h = (r.hamProb * 100).toFixed(1);
        spamPct.textContent = s + '%';
        hamPct.textContent = h + '%';
        barSpam.style.width = s + '%';
        barHam.style.width = h + '%';
        cleanPreview.textContent = r.clean || '(no words after cleaning)';
        tokenInfo.textContent = r.tokens + ' recognized word' + (r.tokens === 1 ? '' : 's') + ' (max 100)';
      }

      btn.addEventListener('click', function () {
        var text = input.value.trim();
        if (!text) { setStatus('Paste an email first.', true); return; }
        btn.disabled = true;
        setStatus('Analyzing...');
        ensureModel().then(function (b) {
          // let the status render before synchronous inference
          setTimeout(function () {
            try {
              showResult(root.SpamDetector.predict(b, text));
              setStatus('Done.');
            } catch (e) {
              setStatus('Prediction error: ' + e.message, true);
            }
            btn.disabled = false;
          }, 20);
        }).catch(function () { btn.disabled = false; });
      });

      document.querySelectorAll('[data-sample]').forEach(function (el) {
        el.addEventListener('click', function () {
          input.value = el.getAttribute('data-sample');
          result.classList.add('hidden');
          setStatus('Sample loaded. Click Analyze Email.');
        });
      });

      // Warm up the model in the background once the page loads.
      if (root.tf) ensureModel().catch(function () {});
    });
  }
})(typeof window !== 'undefined' ? window : globalThis);
