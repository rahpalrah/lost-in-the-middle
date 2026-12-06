def test_azure_endpoints_get_the_key_in_an_api_key_header() -> None:
    from longdoc.openai_client import OpenAIClient

    seen: list[dict[str, str]] = []

    def transport(url, headers, body):  # type: ignore[no-untyped-def]
        from longdoc.http import Response

        seen.append(dict(headers))
        return Response(
            200, {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}, {}
        )

    for base, header in [
        ("https://lavelle-openai-b8fe7c1a.openai.azure.com/openai/v1", "api-key"),
        ("https://x.cognitiveservices.azure.com/openai/v1", "api-key"),
        ("https://api.openai.com/v1", "authorization"),
    ]:
        seen.clear()
        c = OpenAIClient(api_key="k-123", base_url=base, transport=transport)
        c.complete(messages=[{"role": "user", "content": "hi"}], max_tokens=5, model="m")
        assert header in seen[0] and len(seen[0]) == 1, (base, seen[0])
        assert "Bearer" not in seen[0].get("api-key", "")
