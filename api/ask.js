// Vercel serverless function: forwards camera images to Cloudflare Workers AI.
// Keep CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID in Vercel environment variables.

const hits = Object.create(null);
let day = new Date().toDateString();
let total = 0;

// Vercel's default request-body limit can be too small for several camera frames.
module.exports = async (req, res) => {
  if (req.method !== 'POST') {
    res.setHeader('Allow', 'POST');
    return res.status(405).json({ error: 'POST only.' });
  }

  const accountId = process.env.CLOUDFLARE_ACCOUNT_ID;
  const token = process.env.CLOUDFLARE_API_TOKEN;
  if (!accountId || !token) {
    return res.status(500).json({
      error: 'The server is missing its Cloudflare account settings.'
    });
  }

  const { prompt, images } = req.body || {};
  const validBase64 = value =>
    typeof value === 'string' &&
    value.length > 0 &&
    value.length <= 1500000 &&
    value.length % 4 === 0 &&
    /^[A-Za-z0-9+/]+={0,2}$/.test(value);

  if (
    typeof prompt !== 'string' ||
    prompt.trim().length === 0 ||
    prompt.length > 2000 ||
    !Array.isArray(images) ||
    images.length < 1 ||
    images.length > 5 ||
    images.some(image => !validBase64(image))
  ) {
    return res.status(400).json({ error: 'Bad request.' });
  }

  // Simple approximate limits per serverless instance. These are not a global,
  // account-wide quota; Cloudflare's own daily free allowance is the final cap.
  const today = new Date().toDateString();
  if (today !== day) {
    day = today;
    total = 0;
    for (const ip of Object.keys(hits)) delete hits[ip];
  }

  const configuredCap = Number(process.env.DAILY_LIMIT);
  const cap = Number.isFinite(configuredCap) && configuredCap > 0
    ? Math.floor(configuredCap)
    : 300;
  const ip = String(req.headers['x-forwarded-for'] || 'unknown')
    .split(',')[0]
    .trim();

  if (total >= cap || (hits[ip] || 0) >= 100) {
    return res.status(429).json({
      error: 'Bridge has reached its request limit. Please try again later.'
    });
  }
  total++;
  hits[ip] = (hits[ip] || 0) + 1;

  try {
    const content = [
      { type: 'text', text: prompt },
      ...images.map(data => ({
        type: 'image_url',
        image_url: { url: `data:image/jpeg;base64,${data}` }
      }))
    ];

    const endpoint =
      `https://api.cloudflare.com/client/v4/accounts/${encodeURIComponent(accountId)}` +
      '/ai/run/@cf/meta/llama-4-scout-17b-16e-instruct';

    const upstream = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${token}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        messages: [
          {
            role: 'system',
            content: 'You are Bridge, an assistive vision tool. Describe only what is visible. ' +
              'Do not guess or invent details. When text, Braille, money, signs, or a scene is unclear, ' +
              'say so plainly. Keep responses short and clear. Never claim that an area is safe.'
          },
          { role: 'user', content }
        ],
        max_tokens: 400,
        temperature: 0.15
      })
    });

    const data = await upstream.json().catch(() => ({}));
    if (!upstream.ok || data.success === false) {
      const details = Array.isArray(data.errors)
        ? data.errors.map(error => ({ code: error.code, message: error.message }))
        : data.error;
      console.error('Cloudflare Workers AI error', upstream.status, JSON.stringify(details));

      if (upstream.status === 429) {
        return res.status(429).json({
          error: 'The free AI allowance or request limit has been reached. Please try again later.'
        });
      }
      if (upstream.status === 401 || upstream.status === 403) {
        return res.status(502).json({
          error: 'The AI service credentials or permissions need to be checked.'
        });
      }
      return res.status(502).json({ error: 'The AI service had a problem. Try again.' });
    }

    const rawText =
      data.result?.response ??
      data.result?.choices?.[0]?.message?.content ??
      data.choices?.[0]?.message?.content ??
      data.response ??
      '';
    const text = typeof rawText === 'string' ? rawText.trim() : '';

    if (!text) {
      return res.status(502).json({ error: 'The AI returned no readable result. Try again.' });
    }

    res.setHeader('Cache-Control', 'no-store');
    return res.status(200).json({ text });
  } catch (error) {
    console.error('Cloudflare Workers AI request failed:', error?.message || error);
    return res.status(502).json({ error: 'Could not reach the AI service. Check your connection and try again.' });
  }
};

// Keep this after the handler assignment so Vercel receives the configuration.
module.exports.config = {
  api: { bodyParser: { sizeLimit: '8mb' } }
};
