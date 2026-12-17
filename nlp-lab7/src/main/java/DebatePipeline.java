import com.fasterxml.jackson.annotation.JsonIgnore;
import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.function.Consumer;
import java.util.regex.Pattern;

final class DebatePipeline {
    private static final int MEMORY_TURNS = 3;
    private static final Pattern GENERATED_LINK =
            Pattern.compile("(?iu)https?://|www\\.|\\]\\(|(?:[\\p{L}\\p{N}-]+\\.)+[\\p{L}]{2,}/");
    private static final Pattern VERSION_QUESTION = Pattern.compile(
            "(?iu)с\\s+как(?:ой|ого)\\s+(?:версии|релиза|выпуска|года)"
                    + "|когда\\s+(?:это\\s+)?(?:появил|добавил)"
                    + "|(?:which|what)\\s+(?:windows\\s+)?(?:version|release)|since\\s+when");

    private enum Outcome { CLARIFY, NO_LINUX_LINK, NO_LINUX_SEARCH, WINDOWS_SUPPORTED, LINUX_ONLY, WIKI_UNAVAILABLE }
    private enum Verdict { SUPPORTED, REFUTED, INSUFFICIENT }

    private record Turn(String user, String linuxClaim, String bot,
                        @JsonIgnore Check linux, @JsonIgnore Check windows) {}
    private record Source(int id, String title, List<String> passages) {}
    private record Check(Verdict verdict, Wikipedia.Article article, String quote) {
        static Check insufficient() {
            return new Check(Verdict.INSUFFICIENT, null, "");
        }

        Map<String, String> forReply() {
            return Map.of("verdict", verdict.name(), "quote", quote,
                    "url", article == null ? "" : article.url().toASCIIString());
        }
    }

    private final Agents.Analyst analyst;
    private final Agents.Critic critic;
    private final Agents.WindowsPlanner planner;
    private final Agents.Debater debater;
    private final Wikipedia wikipedia;
    private final ObjectMapper json;
    private final Consumer<String> trace;
    private final Deque<Turn> history = new ArrayDeque<>();

    DebatePipeline(Agents.Analyst analyst, Agents.Critic critic, Agents.WindowsPlanner planner, Agents.Debater debater,
                   Wikipedia wikipedia, ObjectMapper json, Consumer<String> trace) {
        this.analyst = analyst;
        this.critic = critic;
        this.planner = planner;
        this.debater = debater;
        this.wikipedia = wikipedia;
        this.json = json;
        this.trace = trace;
    }

    void reset() {
        history.clear();
    }

    String reply(String user) throws InterruptedException {
        List<Wikipedia.Link> links = Wikipedia.linksIn(user);
        List<Map<String, Object>> indexedLinks = new ArrayList<>();
        for (int i = 0; i < links.size(); i++) {
            indexedLinks.add(Map.of("index", i + 1, "url", links.get(i).url().toString()));
        }
        JsonNode analysis = parse(analyst.analyze(encode(Map.of(
                "user", user, "history", List.copyOf(history), "wikipediaLinks", indexedLinks))), "Разбор тезиса");
        String claim = boundedText(analysis, "linuxClaim", 650);
        String focus = boundedText(analysis, "windowsFocus", 450);
        boolean versionQuestion = VERSION_QUESTION.matcher(user).find();
        if (versionQuestion && focus.isBlank()) {
            focus = user.substring(0, Math.min(450, user.length()));
        }
        Check linux = Check.insufficient();
        Check windows = Check.insufficient();
        Outcome outcome = Outcome.CLARIFY;

        if (!claim.isBlank()) {
            trace.accept("Тезис Linux — " + claim);
            String queryRu = query(analysis, "linuxQueryRu", claim);
            String queryEn = query(analysis, "linuxQueryEn", "");
            String firstRu = titleQuery(analysis, "linuxTopicRu", queryRu);
            String firstEn = titleQuery(analysis, "linuxTopicEn", queryEn);
            String linuxKeywords = claim + " " + queryRu + " " + queryEn;
            boolean linuxIncomplete = false;
            Turn previous = links.isEmpty() && !focus.isBlank() ? previousVerifiedTurn(claim) : null;
            if (previous != null) {
                trace.accept("Ветка проверки — подтверждённый тезис Linux из предыдущего хода.");
                linux = previous.linux();
            } else {
                Wikipedia.Retrieval linuxSources;
                if (links.isEmpty()) {
                    trace.accept("Ветка проверки — поиск MediaWiki.");
                    linuxSources = wikipedia.search(firstRu, firstEn, linuxKeywords);
                } else {
                    trace.accept("Ветка проверки — ссылки пользователя на Википедию.");
                    linuxSources = wikipedia.readLinks(selectLinks(links, analysis.path("linkIndexes")),
                            linuxKeywords);
                }
                linux = check("Linux", claim, false, linuxSources.articles(), Map.of());
                linuxIncomplete = linuxSources.incomplete();
                if (links.isEmpty() && linux.verdict() == Verdict.INSUFFICIENT && !linuxIncomplete) {
                    trace.accept("Первых источников недостаточно — расширяем поиск Linux.");
                    Wikipedia.Retrieval retry = wikipedia.searchMore(
                            queryRu, queryEn, firstRu, firstEn, linuxKeywords);
                    linuxIncomplete = retry.incomplete();
                    if (!retry.articles().isEmpty()) {
                        linux = check("Linux", claim, false,
                                mergeArticles(retry.articles(), linuxSources.articles()), Map.of());
                    }
                }
            }
            if (linux.verdict() != Verdict.SUPPORTED) {
                outcome = links.isEmpty() ? Outcome.NO_LINUX_SEARCH : Outcome.NO_LINUX_LINK;
                if (linux.verdict() == Verdict.INSUFFICIENT && linuxIncomplete) {
                    outcome = Outcome.WIKI_UNAVAILABLE;
                }
            } else {
                JsonNode plan = parse(planner.plan(encode(Map.of(
                        "linuxClaim", claim, "linuxQuote", linux.quote(), "windowsFocus", focus,
                        "requiresExplicitVersion", versionQuestion))),
                        "Поиск контраргумента");
                String windowsClaim = boundedText(plan, "windowsClaim", 650);
                if (windowsClaim.isBlank()) {
                    throw new IllegalStateException("Агент Windows вернул пустой тезис.");
                }
                trace.accept("Тезис Windows — " + windowsClaim);
                String windowsRu = query(plan, "queryRu", windowsClaim);
                String windowsEn = query(plan, "queryEn", "");
                String windowsFirstRu = titleQuery(plan, "topicRu", windowsRu);
                String windowsFirstEn = titleQuery(plan, "topicEn", windowsEn);
                String windowsKeywords = windowsClaim + " " + windowsRu + " " + windowsEn;
                Wikipedia.Retrieval windowsSources = wikipedia.search(windowsFirstRu, windowsFirstEn, windowsKeywords);
                boolean needsVersion = versionQuestion || plan.path("needsVersion").asBoolean();
                List<Wikipedia.Article> windowsArticles = new ArrayList<>(windowsSources.articles());
                if (needsVersion && previous != null && previous.windows().article() != null) {
                    Wikipedia.Article earlier = previous.windows().article();
                    if (windowsArticles.stream().noneMatch(article -> article.url().equals(earlier.url()))) {
                        trace.accept("К проверке версии добавлен источник Windows из предыдущего хода.");
                        windowsArticles.add(earlier);
                    }
                }
                Map<String, String> comparison = Map.of("linuxClaim", claim, "linuxQuote", linux.quote(), "windowsFocus", focus);
                windows = check("Windows", windowsClaim, needsVersion, windowsArticles, comparison);
                boolean windowsIncomplete = windowsSources.incomplete();
                if (windows.verdict() == Verdict.INSUFFICIENT && !windowsIncomplete) {
                    trace.accept("Первых источников недостаточно — расширяем поиск Windows.");
                    Wikipedia.Retrieval retry = wikipedia.searchMore(
                            windowsRu, windowsEn, windowsFirstRu, windowsFirstEn, windowsKeywords);
                    windowsIncomplete = retry.incomplete();
                    if (!retry.articles().isEmpty()) {
                        windows = check("Windows", windowsClaim, needsVersion,
                                mergeArticles(retry.articles(), windowsArticles), comparison);
                    }
                }
                outcome = Outcome.LINUX_ONLY;
                if (windows.verdict() == Verdict.SUPPORTED) {
                    outcome = Outcome.WINDOWS_SUPPORTED;
                } else if (windowsIncomplete) {
                    outcome = Outcome.WIKI_UNAVAILABLE;
                }
            }
        }

        trace.accept("Итог — " + outcome);
        String reply = compose(outcome, user, claim, linux, windows);
        if (outcome != Outcome.WIKI_UNAVAILABLE || linux.verdict() == Verdict.SUPPORTED) {
            if (history.size() == MEMORY_TURNS) {
                history.removeFirst();
            }
            history.addLast(new Turn(user, claim, reply, linux, windows));
        }
        return reply;
    }

    private Turn previousVerifiedTurn(String claim) {
        return history.reversed().stream()
                .filter(turn -> turn.linuxClaim().equalsIgnoreCase(claim) && turn.linux().verdict() == Verdict.SUPPORTED)
                .findFirst().orElse(null);
    }

    private Check check(String platform, String claim, boolean needsVersion, List<Wikipedia.Article> articles,
                        Map<String, String> comparison) {
        if (articles.isEmpty()) {
            trace.accept("Критик " + platform + " — источников для проверки нет.");
            return Check.insufficient();
        }
        List<Source> numbered = new ArrayList<>();
        for (int i = 0; i < articles.size(); i++) {
            Wikipedia.Article article = articles.get(i);
            numbered.add(new Source(i + 1, article.title(), article.passages()));
        }
        String context = encode(Map.of(
                "platform", platform, "claim", claim, "requiresExplicitVersion", needsVersion,
                "articles", numbered, "comparison", comparison));
        JsonNode response;
        try {
            response = parse(critic.verify(context), "Критик " + platform);
        } catch (IllegalArgumentException | IllegalStateException e) {
            trace.accept("Критик " + platform + " — ответ не разобран (" + e.getClass().getSimpleName() + ").");
            return Check.insufficient();
        }
        Verdict verdict = switch (response.path("verdict").asText("").toUpperCase(Locale.ROOT)) {
            case "SUPPORTED" -> Verdict.SUPPORTED;
            case "REFUTED" -> Verdict.REFUTED;
            case "INSUFFICIENT" -> Verdict.INSUFFICIENT;
            default -> throw new IllegalStateException("Критик " + platform + " вернул неизвестный вердикт.");
        };
        if (verdict == Verdict.INSUFFICIENT) {
            trace.accept("Критик " + platform + " — " + verdict);
            return Check.insufficient();
        }
        int index = response.path("articleId").asInt(0) - 1;
        String quote = Wikipedia.normalize(response.path("quote").asText(""));
        if (quote.length() < 12 || quote.length() > 500) {
            trace.accept("Критик " + platform + " — недопустимая длина цитаты.");
            return Check.insufficient();
        }
        if (index < 0 || index >= articles.size()
                || articles.get(index).passages().stream().noneMatch(passage -> passage.contains(quote))) {
            index = -1;
            for (int candidate = 0; candidate < articles.size(); candidate++) {
                if (articles.get(candidate).passages().stream().anyMatch(passage -> passage.contains(quote))) {
                    index = candidate;
                    break;
                }
            }
            if (index >= 0) {
                trace.accept("Критик " + platform + " — исправлен номер статьи для дословной цитаты.");
            }
        }
        if (index < 0) {
            trace.accept("Критик " + platform + " — цитата не найдена в указанном источнике.");
            return Check.insufficient();
        }
        trace.accept("Критик " + platform + " — " + verdict + ". Цитата — «" + quote + "»");
        return new Check(verdict, articles.get(index), quote);
    }

    private String compose(Outcome outcome, String user, String claim, Check linux, Check windows) {
        if (outcome == Outcome.WIKI_UNAVAILABLE) {
            if (linux.verdict() == Verdict.SUPPORTED) {
                return "Твой тезис о Linux подтвердился (" + linux.article().url().toASCIIString()
                        + "). Проверка аналога в Windows запнулась на Википедии. "
                        + "Давай повторим этот раунд, когда она ответит.";
            }
            return "Википедия не ответила на часть запросов. Повтори тезис, и я проверю его ещё раз.";
        }
        try {
            String answer = debater.answer(encode(Map.of(
                    "user", user, "history", List.copyOf(history), "outcome", outcome.name(),
                    "linuxClaim", claim, "linuxEvidence", linux.forReply(), "windowsEvidence", windows.forReply())));
            Check requiredSource = outcome == Outcome.WINDOWS_SUPPORTED ? windows : linux;
            if (answer != null && !answer.isBlank() && answer.length() <= 3500
                    && hasOnlyVerifiedLinks(answer, linux, windows)
                    && (requiredSource.article() == null
                        || answer.contains(requiredSource.article().url().toASCIIString()))) {
                return answer.strip();
            }
            trace.accept("Реплика модели не прошла проверку формата.");
        } catch (RuntimeException e) {
            trace.accept("Агент ответа — " + e.getClass().getSimpleName());
        }
        return switch (outcome) {
            case CLARIFY -> "Давай конкретнее. Чем Linux отличился на этот раз?";
            case NO_LINUX_LINK -> "Твой пруф тезис не подтверждает. Ты статью хоть открыл? Перечитай и покажи нужное место.";
            case NO_LINUX_SEARCH -> linux.verdict() == Verdict.REFUTED
                    ? "Источник говорит обратное (" + linux.article().url().toASCIIString()
                            + "). Перечитай статью, прежде чем учить меня выбирать ОС."
                    : "В Википедии я пока не нашёл подтверждения. Есть статья по теме? Кидай, посмотрим.";
            case WINDOWS_SUPPORTED -> "В Windows с этим тоже справляются. Почитай "
                    + windows.article().url().toASCIIString() + ", прежде чем раздавать Linux медали.";
            case LINUX_ONLY -> "Этот аргумент в пользу Linux подтверждён ("
                    + linux.article().url().toASCIIString() + "). Сопоставимого свойства Windows "
                    + "я пока не подтвердил. Тут очко тебе, самодовольный умник. Доволен?";
            case WIKI_UNAVAILABLE -> throw new IllegalStateException("Сбой Википедии обработан отдельно.");
        };
    }

    private static boolean hasOnlyVerifiedLinks(String answer, Check linux, Check windows) {
        String remaining = answer;
        for (Check check : List.of(linux, windows)) {
            if (check.article() != null) {
                remaining = remaining.replace(check.article().url().toASCIIString(), "");
            }
        }
        return !GENERATED_LINK.matcher(remaining).find();
    }

    private static List<Wikipedia.Link> selectLinks(List<Wikipedia.Link> links, JsonNode indexes) {
        Set<Wikipedia.Link> selected = new LinkedHashSet<>();
        for (JsonNode node : indexes) {
            int index = node.asInt(0) - 1;
            if (index >= 0 && index < links.size()) {
                selected.add(links.get(index));
            }
        }
        return selected.isEmpty() ? links : List.copyOf(selected);
    }

    private static String query(JsonNode response, String name, String fallback) {
        String text = boundedText(response, name, 180);
        if (!text.isBlank()) {
            return text;
        }
        return fallback.substring(0, Math.min(180, fallback.length()));
    }

    private static String titleQuery(JsonNode response, String name, String fallback) {
        String topic = query(response, name, "");
        if (topic.isBlank()) {
            return fallback;
        }
        return topic.startsWith("intitle:") ? topic : "intitle:\"" + topic.replace("\"", "") + "\"";
    }

    private static List<Wikipedia.Article> mergeArticles(List<Wikipedia.Article> first, List<Wikipedia.Article> earlier) {
        List<Wikipedia.Article> merged = new ArrayList<>(first);
        for (Wikipedia.Article article : earlier) {
            if (merged.stream().noneMatch(candidate -> candidate.url().equals(article.url()))) {
                merged.add(article);
            }
        }
        return merged;
    }

    private static String boundedText(JsonNode response, String field, int limit) {
        String text = Wikipedia.normalize(response.path(field).asText(""));
        return text.substring(0, Math.min(limit, text.length()));
    }

    private String encode(Object value) {
        try {
            return json.writeValueAsString(value);
        } catch (JsonProcessingException e) {
            throw new IllegalStateException("Не удалось подготовить вход агента.", e);
        }
    }

    private JsonNode parse(String reply, String stage) {
        if (reply == null) {
            throw new IllegalStateException(stage + " — пустой ответ модели.");
        }
        String body = reply.strip();
        if (body.startsWith("```") && body.endsWith("```") && body.indexOf('\n') >= 0) {
            body = body.substring(body.indexOf('\n') + 1, body.length() - 3).strip();
        }
        try {
            JsonNode result = json.readTree(body);
            if (result != null && result.isObject()) {
                return result;
            }
        } catch (JsonProcessingException e) {
            throw new IllegalStateException(stage + " — модель вернула некорректный JSON.", e);
        }
        throw new IllegalStateException(stage + " — ожидался объект JSON.");
    }
}
