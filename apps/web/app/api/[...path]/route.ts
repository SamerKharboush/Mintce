export const dynamic = "force-dynamic";

type RouteContext = { params: Promise<{ path: string[] }> };

const API_BASE_URL = process.env.API_BASE_URL ?? "http://localhost:8000";

function upstreamUrl(path: string[]): string {
  if (path[0] === "health") {
    return `${API_BASE_URL}/health/${path.slice(1).join("/")}`;
  }
  return `${API_BASE_URL}/api/v1/${path.join("/")}`;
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
