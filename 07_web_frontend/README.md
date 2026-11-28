# Web Frontend — https://gated-fusion.app/

React 19 + Vite + Tailwind CSS 4, deployed on Vercel. Talks to the Hugging Face Space backend through `@gradio/client` (see [`../08_web_server_hf_space`](../08_web_server_hf_space)).

- **Upload image** (default tab): drag-and-drop 1–8 dermoscopic images → `/predict_uploaded_images`. Shows the gate decision per image, the averaged 7-class probabilities and latency.
- **Held-out test set:** folder browser per disease class with lesion thumbnails (`/get_lesion_thumbnails`); select up to 6 lesions, preview all their images and classify them against the ground truth (`/evaluate_test_lesion`).

```bash
npm install
npm run dev      # local
npm run build    # production build in dist/
vercel deploy --prod
```

`VITE_HF_TOKEN` (see `.env.example`) is optional; the Space is public.
