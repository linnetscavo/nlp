import dev.langchain4j.agent.tool.P;
import dev.langchain4j.agent.tool.Tool;

import java.io.IOException;
import java.net.HttpURLConnection;
import java.net.Inet6Address;
import java.net.InetAddress;
import java.net.Proxy;
import java.net.URI;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.Set;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;

public final class UrlTool {
    private static final Pattern URL = Pattern.compile("https?://[^\\s<>\\\"']+", Pattern.CASE_INSENSITIVE);
    private static final Pattern CHARSET = Pattern.compile(
            "(?:^|;)\\s*charset\\s*=\\s*\"?([^;\\s\"]+)", Pattern.CASE_INSENSITIVE);
    private static final int MAX_BYTES = 4096;
    private static final int TIMEOUT_MS = 5000;

    private volatile Set<URI> allowedUrls = Set.of();
    private volatile String unsupportedContentType;

    void setQuestion(String question) {
        unsupportedContentType = null;
        allowedUrls = URL.matcher(question).results()
                .flatMap(match -> Stream.of(
                        parseUrl(match.group()),
                        parseUrl(match.group().replaceFirst("[.,!?;)]+$", ""))))
                .filter(uri -> uri != null)
                .collect(Collectors.toUnmodifiableSet());
    }

    boolean hasUrls() {
        return !allowedUrls.isEmpty();
    }

    String unsupportedContentType() {
        return unsupportedContentType;
    }

    @Tool("Fetches the HTML or text of the exact public HTTP(S) URL supplied in the current user message.")
    public String fetchURL(@P("The exact public HTTP(S) URL supplied by the user") String url) {
        URI uri = parseUrl(url);
        if (uri == null || !allowedUrls.contains(uri)) {
            System.out.println("[vLLM -> Java] fetchURL: missing or invalid URL");
            return "Use a public HTTP(S) URL supplied in the current user message.";
        }

        System.out.println("[vLLM -> Java] fetchURL(" + uri + ")");
        try {
            for (InetAddress address : InetAddress.getAllByName(uri.getHost())) {
                if (!isPublic(address)) {
                    return "This URL resolves to a local or reserved address. Ask for a public web page.";
                }
            }
            return fetch(uri);
        } catch (IOException error) {
            System.err.println("[fetchURL] " + error.getClass().getSimpleName());
            return "Could not download the page. Ask the user to check the URL.";
        }
    }

    private String fetch(URI uri) throws IOException {
        var connection = (HttpURLConnection) uri.toURL().openConnection(Proxy.NO_PROXY);
        connection.setInstanceFollowRedirects(false);
        connection.setConnectTimeout(TIMEOUT_MS);
        connection.setReadTimeout(TIMEOUT_MS);
        try {
            int status = connection.getResponseCode();
            if (status >= 300 && status < 400) {
                return "The URL redirects. Ask the user for the final page URL.";
            }
            if (status < 200 || status >= 300) {
                return "The page returned HTTP " + status + ". Ask the user to check the URL.";
            }

            String contentType = connection.getContentType();
            String mediaType = contentType == null ? "" : contentType.split(";", 2)[0].strip().toLowerCase(Locale.ROOT);
            System.out.println("[fetchURL] HTTP " + status + " | " + mediaType);
            if (!mediaType.startsWith("text/") && !mediaType.equals("application/xhtml+xml")) {
                unsupportedContentType = mediaType.isEmpty() ? "missing" : mediaType;
                return "Content-Type is " + unsupportedContentType
                        + ". Think again and ask the user for an HTML or text page instead.";
            }

            try (var body = connection.getInputStream()) {
                byte[] bytes = body.readNBytes(MAX_BYTES + 1);
                String text = new String(bytes, 0, Math.min(bytes.length, MAX_BYTES), charset(contentType));
                return bytes.length > MAX_BYTES ? text + "\n[Page truncated after " + MAX_BYTES + " bytes.]" : text;
            }
        } finally {
            connection.disconnect();
        }
    }

    private static URI parseUrl(String value) {
        if (value == null) {
            return null;
        }
        try {
            URI uri = URI.create(value);
            if (uri.getHost() == null || uri.getRawUserInfo() != null
                    || !("http".equalsIgnoreCase(uri.getScheme()) || "https".equalsIgnoreCase(uri.getScheme()))) {
                return null;
            }
            return uri.getRawPath().isEmpty()
                    ? URI.create(value.replaceFirst("(?i)^(https?://[^/?#]+)", "$1/"))
                    : uri;
        } catch (IllegalArgumentException error) {
            return null;
        }
    }

    private static boolean isPublic(InetAddress address) {
        if (address.isAnyLocalAddress() || address.isLoopbackAddress() || address.isLinkLocalAddress()
                || address.isSiteLocalAddress() || address.isMulticastAddress()) {
            return false;
        }
        byte[] bytes = address.getAddress();
        if (address instanceof Inet6Address) {
            return (bytes[0] & 0xE0) == 0x20;
        }
        int first = Byte.toUnsignedInt(bytes[0]);
        int second = Byte.toUnsignedInt(bytes[1]);
        return first != 0 && first < 224 && !(first == 100 && second >= 64 && second <= 127)
                && !(first == 198 && (second == 18 || second == 19));
    }

    private static Charset charset(String contentType) {
        var matcher = CHARSET.matcher(contentType);
        if (matcher.find()) {
            try {
                return Charset.forName(matcher.group(1));
            } catch (IllegalArgumentException error) {
                return StandardCharsets.UTF_8;
            }
        }
        return StandardCharsets.UTF_8;
    }
}
