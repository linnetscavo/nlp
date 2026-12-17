import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.net.URI;
import java.net.URISyntaxException;
import java.net.URLDecoder;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.time.Instant;
import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.function.Consumer;
import java.util.regex.MatchResult;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

final class Wikipedia {
    static final int MAX_LINKS = 3;
    private static final int PASSAGE_LENGTH = 1400;
    private static final Duration REQUEST_TIMEOUT = Duration.ofSeconds(8);
    private static final Duration DEFAULT_BACKOFF = Duration.ofSeconds(5);
    private static final Map<String, String> EXTRACT_PARAMETERS = Map.of(
            "action", "query", "prop", "extracts", "redirects", "1",
            "explaintext", "1", "exsectionformat", "plain");
    private static final Pattern URL = Pattern.compile(
            "(?iu)(?<![\\p{L}\\p{N}.@/:?=&_%+~-])(?:https?://|(?:[a-z0-9-]+\\.)*wikipedia\\.org(?=[/#?]|$))"
                    + "[^\\s<>\\[\\]\"«»]*");
    private static final Pattern WIKI_HOST = Pattern.compile("(?:[a-z0-9-]+\\.)*wikipedia\\.org");
    private static final Pattern SPACE = Pattern.compile("(?U)\\s+");
    private static final Pattern WORD = Pattern.compile("[\\p{L}\\p{N}]{3,}");
    private static final Set<String> COMMON_WORDS = Set.of(
            "linux", "windows", "microsoft", "the", "with", "and", "can", "for", "does",
            "это", "или", "есть", "можно", "поддержка", "поддерживает", "позволяет");

    record Link(String host, URI url) {}
    record Article(String title, URI url, List<String> passages) {}
    record Retrieval(List<Article> articles, boolean incomplete) {}

    private final HttpClient http = HttpClient.newBuilder()
            .connectTimeout(REQUEST_TIMEOUT)
            .followRedirects(HttpClient.Redirect.NEVER)
            .build();
    private final ObjectMapper json;
    private final Consumer<String> trace;
    private final Map<URI, JsonNode> cache = new LinkedHashMap<>();
    private Instant retryAt = Instant.MIN;

    Wikipedia(ObjectMapper json, Consumer<String> trace) {
        this.json = json;
        this.trace = trace;
    }

    static List<Link> linksIn(String message) {
        Set<Link> links = new LinkedHashSet<>();
        for (String token : URL.matcher(message).results().map(MatchResult::group).toList()) {
            try {
                String cleaned = trimUrl(token);
                boolean hasScheme = cleaned.regionMatches(true, 0, "http://", 0, 7)
                        || cleaned.regionMatches(true, 0, "https://", 0, 8);
                URI url = URI.create(hasScheme ? cleaned : "https://" + cleaned);
                String host = url.getHost();
                if (host == null || url.getUserInfo() != null || url.getPort() != -1) {
                    continue;
                }
                host = host.toLowerCase(Locale.ROOT);
                if (!WIKI_HOST.matcher(host).matches()) {
                    continue;
                }
                host = host.replaceFirst("\\.m\\.wikipedia\\.org$", ".wikipedia.org");
                if (Set.of("wikipedia.org", "www.wikipedia.org", "m.wikipedia.org").contains(host)) {
                    host = "en.wikipedia.org";
                }
                links.add(new Link(host, url));
                if (links.size() == MAX_LINKS) {
                    break;
                }
            } catch (IllegalArgumentException ignored) {
                // A malformed URL cannot identify a Wikipedia article.
            }
        }
        return List.copyOf(links);
    }

    Retrieval readLinks(List<Link> links, String keywords) throws InterruptedException {
        List<Article> articles = new ArrayList<>();
        boolean incomplete = false;
        for (Link link : links) {
            Map<String, String> page = pageParameters(link.url());
            if (page.isEmpty()) {
                trace.accept("Ссылка не указывает на поддерживаемую страницу статьи.");
                continue;
            }
            try {
                Article article = readArticle(link.host(), page, keywords);
                if (article != null) {
                    articles.add(article);
                }
            } catch (IOException e) {
                incomplete = true;
                trace.accept(link.host() + " — " + e.getMessage());
            }
        }
        return new Retrieval(articles, incomplete);
    }

    Retrieval search(String queryRu, String queryEn, String claim) throws InterruptedException {
        List<Article> articles = new ArrayList<>();
        boolean incomplete = searchEdition("ru.wikipedia.org", queryRu, claim, 0, articles);
        incomplete |= searchEdition("en.wikipedia.org", queryEn, claim, 0, articles);
        return new Retrieval(articles, incomplete);
    }

    Retrieval searchMore(String queryRu, String queryEn, String firstRu, String firstEn, String claim)
            throws InterruptedException {
        List<Article> articles = new ArrayList<>();
        boolean incomplete = searchEdition("ru.wikipedia.org", queryRu, claim,
                queryRu.equalsIgnoreCase(firstRu) ? 1 : 0, articles);
        incomplete |= searchEdition("en.wikipedia.org", queryEn, claim,
                queryEn.equalsIgnoreCase(firstEn) ? 1 : 0, articles);
        return new Retrieval(articles, incomplete);
    }

    private boolean searchEdition(String host, String query, String claim, int offset, List<Article> articles)
            throws InterruptedException {
        if (query.isBlank()) {
            return false;
        }
        try {
            trace.accept("Поиск " + host + " — " + query + (offset > 0 ? " (следующая статья)" : ""));
            Article article = readArticle(host, Map.of(
                    "generator", "search", "gsrnamespace", "0", "gsrsearch", query,
                    "gsrlimit", "1", "gsroffset", Integer.toString(offset)),
                    query + " " + claim);
            if (article != null) {
                articles.add(article);
            }
            return false;
        } catch (IOException e) {
            trace.accept(host + " — " + e.getMessage());
            return true;
        }
    }

    private Article readArticle(String host, Map<String, String> page, String keywords)
            throws IOException, InterruptedException {
        Map<String, String> parameters = new LinkedHashMap<>(page);
        parameters.putAll(EXTRACT_PARAMETERS);
        JsonNode result = request(host, parameters).path("query").path("pages").path(0);
        String title = result.path("title").asText("");
        String extract = normalize(result.path("extract").asText(""));
        if (title.isBlank() || extract.isBlank()) {
            return null;
        }
        try {
            URI canonical = new URI("https", host, "/wiki/" + title.replace(' ', '_'), null);
            trace.accept("Прочитана статья — " + canonical.toASCIIString());
            return new Article(title, canonical, selectPassages(extract, keywords));
        } catch (URISyntaxException e) {
            throw new IOException("Некорректное название статьи.", e);
        }
    }

    private JsonNode request(String host, Map<String, String> parameters) throws IOException, InterruptedException {
        String query = parameters.entrySet().stream()
                .sorted(Map.Entry.comparingByKey())
                .map(entry -> entry.getKey() + "=" + URLEncoder.encode(entry.getValue(), StandardCharsets.UTF_8))
                .collect(Collectors.joining("&"));
        URI endpoint = URI.create("https://" + host + "/w/api.php?format=json&formatversion=2&" + query);
        JsonNode cached = cache.get(endpoint);
        if (cached != null) {
            return cached;
        }
        if (Instant.now().isBefore(retryAt)) {
            long seconds = Duration.between(Instant.now(), retryAt).toSeconds() + 1;
            throw new IOException("MediaWiki просит подождать ещё " + seconds + " сек.");
        }
        HttpRequest request = HttpRequest.newBuilder(endpoint)
                .timeout(REQUEST_TIMEOUT)
                .header("User-Agent", "NlpLab7WikipediaDebate/1.0 (educational console application)")
                .header("Accept", "application/json")
                .GET()
                .build();
        HttpResponse<String> response = http.send(request, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
        if (response.statusCode() == 429 || response.statusCode() == 503) {
            retryAt = retryAfter(response.headers().firstValue("Retry-After").orElse(""));
        }
        if (response.statusCode() != 200) {
            throw new IOException("MediaWiki HTTP " + response.statusCode());
        }
        JsonNode body = json.readTree(response.body());
        if (body == null || !body.isObject() || body.has("error")
                || (!body.has("query") && !body.path("batchcomplete").asBoolean())) {
            throw new IOException("Некорректный ответ MediaWiki.");
        }
        if (cache.size() >= 32) {
            cache.remove(cache.keySet().iterator().next());
        }
        cache.put(endpoint, body);
        return body;
    }

    private static Instant retryAfter(String header) {
        Instant now = Instant.now();
        try {
            if (header.matches("[0-9]{1,9}")) {
                return now.plusSeconds(Long.parseLong(header));
            }
            return ZonedDateTime.parse(header, DateTimeFormatter.RFC_1123_DATE_TIME).toInstant();
        } catch (DateTimeParseException e) {
            return now.plus(DEFAULT_BACKOFF);
        }
    }

    private static Map<String, String> pageParameters(URI url) {
        String path = url.getPath();
        if (path == null) {
            return Map.of();
        }
        if (path.startsWith("/wiki/") && path.length() > "/wiki/".length()) {
            return Map.of("titles", escapeTitle(path.substring("/wiki/".length())));
        }
        if (!Set.of("/", "", "/w/index.php", "/index.php").contains(path) || url.getRawQuery() == null) {
            return Map.of();
        }
        for (String pair : url.getRawQuery().split("&")) {
            if (pair.startsWith("title=") && pair.length() > "title=".length()) {
                return Map.of("titles", escapeTitle(URLDecoder.decode(pair.substring("title=".length()), StandardCharsets.UTF_8)));
            }
            if (pair.matches("curid=[1-9][0-9]{0,15}")) {
                return Map.of("pageids", pair.substring("curid=".length()));
            }
        }
        return Map.of();
    }

    private static String escapeTitle(String title) {
        // The unit separator makes MediaWiki treat a literal pipe as part of one title.
        return title.indexOf('|') >= 0 ? "\u001f" + title : title;
    }

    private static List<String> selectPassages(String extract, String keywords) {
        List<String> windows = new ArrayList<>();
        int start = 0;
        while (start < extract.length()) {
            int end = Math.min(start + PASSAGE_LENGTH, extract.length());
            if (end < extract.length()) {
                int wordBoundary = extract.lastIndexOf(' ', end);
                if (wordBoundary > start + PASSAGE_LENGTH / 2) {
                    end = wordBoundary;
                }
            }
            windows.add(extract.substring(start, end).strip());
            if (end == extract.length()) {
                break;
            }
            int overlap = extract.indexOf(' ', end - 180);
            start = overlap > start && overlap < end ? overlap + 1 : end;
        }
        Set<String> terms = WORD.matcher(keywords.toLowerCase(Locale.ROOT)).results()
                .map(MatchResult::group).filter(term -> !COMMON_WORDS.contains(term))
                .collect(Collectors.toSet());
        List<String> selected = new ArrayList<>();
        selected.add(windows.getFirst());
        windows.stream().skip(1)
                .sorted(Comparator.comparingLong((String passage) -> {
                    String lower = passage.toLowerCase(Locale.ROOT);
                    return terms.stream().filter(lower::contains).count();
                }).reversed())
                .limit(4)
                .forEach(selected::add);
        return List.copyOf(selected);
    }

    static String normalize(String text) {
        return SPACE.matcher(text).replaceAll(" ").strip();
    }

    private static String trimUrl(String token) {
        String result = token.replaceFirst("[.,;:!?»]+$", "");
        long balance = result.chars().filter(ch -> ch == '(').count()
                - result.chars().filter(ch -> ch == ')').count();
        while (balance < 0 && result.endsWith(")")) {
            result = result.substring(0, result.length() - 1);
            balance++;
        }
        return result;
    }
}
