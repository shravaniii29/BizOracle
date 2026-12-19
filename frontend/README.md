# BizOracle — Frontend (F1)

React + Vite web app: the public landing page and the business dashboard. It reads everything from the S1 FastAPI
backend; it computes no KPI and adds no endpoint.

## Run (Windows, development)

Requires Node.js 20.19+ or 22.12+.

1. Start the backend from the project folder (see `docs/backend-api.md`):

   ```
   .venv\Scripts\python.exe -m uvicorn backend.app.main:create_app --factory --reload --port 8000
   ```

2. In a second terminal:

   ```
   cd frontend
   npm install
   npm run dev
   ```

3. Open http://localhost:5173. The dev server proxies `/api` to `http://127.0.0.1:8000`, so no CORS setup is needed.

`npm run build` writes a static build to `frontend/dist/`; `npm run preview` serves it on port 4173 with the same
proxy. For a deployed build, set `VITE_API_BASE` to the backend URL at build time (and add that origin to the
backend's `CORS_ORIGINS`).

## Pages

| Path | Page | Data (S1 endpoints) |
|---|---|---|
| `/` | Landing page | `/api/meta`, `/api/dashboard/summary`, `/api/dashboard/trends` |
| `/app` | Overview | summary, `/api/kpis/operating_profit`, `/api/kpis/repeat_rate`, trends, categories, inventory, expenses, analyst conversations |
| `/app/sales` | Sales & Revenue | summary, trends, products, expenses, returns |
| `/app/inventory` | Inventory | inventory |
| `/app/customers` | Customer Insights | customers, trends |
| `/app/marketing` | Marketing | marketing, trends |
| `/app/analyst` | AI Analyst | `POST /api/analyst/chat`, conversations |

- **Period:** the header's date chip selects a complete calendar month of the data window. Changes are shown
  against the previous calendar month ("vs last month").
- **Alerts:** the Overview alerts and the header bell use existing signals: underperforming categories, the
  inventory shortage list and rising expenses. Anomaly detection arrives with the ML stage.
- **Analyst session:** the browser keeps a random session id (`X-Session-Id`) in local storage, so its
  conversations persist across reloads.

## Design

The UI follows the Google Stitch project "BizOracle: AI Business Intelligence": the screens *Public Landing Page
(Refined)* and *Business Dashboard (Refined)*. Colour, type, spacing and radius tokens are taken from those screens'
HTML (`src/styles/tokens.css`). Styling is plain CSS with CSS Modules; charts use Recharts. Fonts (Inter, Playfair
Display) and icons (Material Symbols Outlined) load from Google Fonts.

- Logo: `public/brand/bizoracle-logo.png`, used unchanged.
- Hero image: `src/assets/hero-sculpture.png`, the image generated in the Stitch project, used unchanged.

## Layout

```
frontend/
  index.html, vite.config.js, package.json
  public/brand/            logo
  src/
    main.jsx, App.jsx      entry and routes
    api/client.js          S1 client (envelopes, cache, session id)
    lib/                   router, app state, data readers, formatting, periods, markdown
    components/            layout (shell), ui (cards, pills, tables), charts
    pages/                 Landing, Overview, Sales, Inventory, Customers, Marketing, Analyst
    styles/                tokens and global styles
```
