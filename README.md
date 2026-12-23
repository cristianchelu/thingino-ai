# Try the T31 detector

The page at https://cristianchelu.github.io/thingino-ai/: three small person / pet / vehicle nets running in the browser (WebGPU, or plain JavaScript).
Static files only. Pictures stay in the browser.

- `nets/`: the nets. `index.json` holds their graphs, scores and camera times, the `.bin` files their weights (little-endian float32). The weights are licensed CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/).
- `source/`: the page's source. The build puts the nets in `public/nets/` with `make_nets.py`; copy `nets/` there instead. Then `npm ci && npx vite build`.
- `LICENSE-react.txt`: React (MIT), the only library in the built page.

The model for the camera (OGX): release [model-rv_e90-v1](https://github.com/cristianchelu/thingino-ai/releases/tag/model-rv_e90-v1), branch
[models/rv-e90-384x224](https://github.com/cristianchelu/thingino-ai/tree/models/rv-e90-384x224).
