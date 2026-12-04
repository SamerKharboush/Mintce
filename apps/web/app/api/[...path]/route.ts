export const dynamic = "force-dynamic";

type RouteContext = { params: Promise<{ path: string[] }> };

// Read per request, not at module load, so the proxy follows a changed API_BASE_URL without
// a rebuild -- the behaviour docs/DEPLOYMENT.md documents.
function upstreamUrl(path: string[]): string {
  const base = process.env.API_BASE_URL ?? "http://localhost:8000";
  if (path[0] === "health") {
    return `${base}/health/${path.slice(1).join("/")}`;
  }
  return `${base}/api/v1/${path.join("/")}`;
}

async function forward(request: Request, context: RouteContext, method: "GET" | "POST") {
  const { path } = await context.params;
  const headers = new Headers();
  const contentType = request.headers.get("content-type");
  if (contentType) headers.set("content-type", contentType);

  try {
    const response = await fetch(upstreamUrl(path), {
      method,
      headers,
      body: method === "POST" ? await request.text() : undefined,
      cache: "no-store",
    });
    return new Response(await response.text(), {
      status: response.status,
      headers: {
        "content-type": response.headers.get("content-type") ?? "application/json",
        "cache-control": "no-store",
      },
    });
  } catch (error) {
    const detail = error instanceof Error ? error.message : "Unknown API connection error";
    return Response.json({ detail: `Discovery API is unavailable: ${detail}` }, { status: 502 });
  }
}

export async function GET(request: Request, context: RouteContext) {
  return forward(request, context, "GET");
}

export async function POST(request: Request, context: RouteContext) {
  return forward(request, context, "POST");
}
