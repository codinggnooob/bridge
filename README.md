# Bridge — Cloudflare Workers AI migration

## Files
- `index.html`: updated frontend; vision requests still call `/api/ask`.
- `api/ask.js`: Vercel serverless route for Cloudflare Workers AI.

## Vercel setup
1. Put `index.html` in the project root (or your existing static-site location).
2. Put `ask.js` at `api/ask.js` so the route is `/api/ask`.
3. In Cloudflare, open Workers AI, choose **Use REST API**, create a **Workers AI API Token**, and copy the Account ID.
4. In Vercel → Project → Settings → Environment Variables, add:
   - `CLOUDFLARE_ACCOUNT_ID` = your Cloudflare Account ID
   - `CLOUDFLARE_API_TOKEN` = your Workers AI API token
   - `DAILY_LIMIT` = optional; defaults to 300 requests per serverless instance (approximate limit, not a global quota)
5. Redeploy the Vercel project.

Keep the Cloudflare token in Vercel environment variables only. Do not put it in `index.html`, commit it to Git, or share it in chat.

## Free-tier note
Workers AI currently includes 10,000 Neurons/day on Workers Free. When the daily limit is exceeded, requests fail until reset; exceeding the allowance does not automatically make the Free plan paid. Do not upgrade to a paid plan or add paid billing if you need to keep this at zero cost. Check the current dashboard/pricing before public deployment.

## Limitations
This was syntax-checked but not tested against a live Cloudflare account. Camera images are sent to Cloudflare for inference. Llama 4 Scout is listed as a vision model with zero data retention, but this does not mean images never leave the phone. Bridge is experimental and must not replace a cane, guide, interpreter, or other established accessibility support.
