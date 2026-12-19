import { NextRequest, NextResponse } from "next/server";

export const dynamic = "force-dynamic";

const API_INTERNAL_URL = (
  process.env.API_INTERNAL_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");

async function proxyRequest(
  req: NextRequest,
  context: { params: Promise<{ path: string[] }> }
): Promise<NextResponse> {
  const { path } = await context.params;
  const search = req.nextUrl.search || "";
  const targetUrl = `${API_INTERNAL_URL}/api/${path.join("/")}${search}`;

  const forwardHeaders = new Headers();
  const passthrough = [
    "content-type",
    "accept",
    "x-device-id",
    "x-forwarded-for",
    "x-real-ip",
    "cookie",
  ];
  for (const name of passthrough) {
    const val = req.headers.get(name);
    if (val) forwardHeaders.set(name, val);
  }
  const origHost = req.headers.get("x-forwarded-host") || req.headers.get("host");
  if (origHost) {
    forwardHeaders.set("x-original-host", origHost);
  }

  const method = req.method.toUpperCase();
  const hasBody = method !== "GET" && method !== "HEAD";
  const body = hasBody ? await req.arrayBuffer() : undefined;

  try {
    const upstream = await fetch(targetUrl, {
      method,
      headers: forwardHeaders,
      body: body && body.byteLength > 0 ? body : undefined,
      cache: "no-store",
      signal: AbortSignal.timeout(120_000),
    });

    const responseHeaders = new Headers();
    const upstreamContentType = upstream.headers.get("content-type");
    if (upstreamContentType) {
      responseHeaders.set("content-type", upstreamContentType);
    }
    responseHeaders.set("cache-control", "no-store");

    const data = await upstream.arrayBuffer();
    return new NextResponse(data, {
      status: upstream.status,
      statusText: upstream.statusText,
      headers: responseHeaders,
    });
  } catch (err) {
    const message =
      err instanceof Error && err.name === "TimeoutError"
        ? "İstek zaman aşımına uğradı. Lütfen tekrar dene."
        : "Sunucuya şu an ulaşılamıyor. Lütfen biraz sonra tekrar dene.";
    return NextResponse.json({ detail: message }, { status: 502 });
  }
}

export const GET = proxyRequest;
export const POST = proxyRequest;
export const PUT = proxyRequest;
export const PATCH = proxyRequest;
export const DELETE = proxyRequest;
