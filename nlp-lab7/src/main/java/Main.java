import com.fasterxml.jackson.databind.ObjectMapper;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.service.AiServices;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.Map;
import java.util.function.Consumer;
import java.util.regex.Pattern;

public final class Main {
    private static final String DEFAULT_API_URL = "https://api.deepseek.com";
    private static final String DEFAULT_MODEL = "deepseek-flash";
    private static final int MAX_INPUT_LENGTH = 2_000;
    private static final Pattern TERMINAL_CONTROLS = Pattern.compile("[\\p{Cc}&&[^\\n\\t]]");

    private Main() {}

    public static void main(String[] args) throws IOException {
        PrintWriter out = new PrintWriter(System.out, true, StandardCharsets.UTF_8);
        PrintWriter err = new PrintWriter(System.err, true, StandardCharsets.UTF_8);
        String key = System.getenv("DEEPSEEK_API_KEY");
        if (key == null || key.isBlank()) {
            err.println("Укажи переменную DEEPSEEK_API_KEY и запусти чат снова.");
            System.exit(2);
            return;
        }

        String baseUrl = environment("DEEPSEEK_BASE_URL", DEFAULT_API_URL);
        var modelBuilder = OpenAiChatModel.builder()
                .baseUrl(baseUrl)
                .apiKey(key.strip())
                .modelName(environment("DEEPSEEK_MODEL", DEFAULT_MODEL))
                .timeout(Duration.ofSeconds(25))
                .maxTokens(850)
                .maxRetries(0)
                .logRequests(false)
                .logResponses(false);
        boolean officialDeepSeek = baseUrl.matches("https://api\\.deepseek\\.com(?:/v1)?/?");
        if (officialDeepSeek) {
            modelBuilder.customParameters(Map.of("thinking", Map.of("type", "disabled")));
        }
        ChatModel textModel = modelBuilder.build();
        ChatModel jsonModel = officialDeepSeek ? modelBuilder.responseFormat("json_object").build() : textModel;

        Trace trace = new Trace(err);
        ObjectMapper json = new ObjectMapper();
        DebatePipeline pipeline = new DebatePipeline(
                AiServices.create(Agents.Analyst.class, jsonModel),
                AiServices.create(Agents.Critic.class, jsonModel),
                AiServices.create(Agents.WindowsPlanner.class, jsonModel),
                AiServices.create(Agents.Debater.class, textModel),
                new Wikipedia(json, trace), json, trace);

        out.println("Асоциальный Linux-хейтер");
        out.println("Хвали Linux. Если есть пруф из Википедии, кидай его сюда.");
        out.println("/trace — этапы проверки, /reset — новый спор, /exit — выход.");

        try (BufferedReader input = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
            while (true) {
                out.print("\nТы > ");
                out.flush();
                String line = input.readLine();
                if (line == null || line.strip().equalsIgnoreCase("/exit")) {
                    break;
                }
                String message = line.strip();
                if (message.isEmpty()) {
                    continue;
                }
                if (message.equalsIgnoreCase("/reset")) {
                    pipeline.reset();
                    out.println("Начинаем новый спор.");
                    continue;
                }
                if (message.equalsIgnoreCase("/trace")) {
                    trace.toggle(out);
                    continue;
                }
                if (message.length() > MAX_INPUT_LENGTH) {
                    out.println("Сократи реплику до " + MAX_INPUT_LENGTH + " символов.");
                    continue;
                }
                try {
                    out.println("Бот > " + printable(pipeline.reply(message)));
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    break;
                } catch (RuntimeException e) {
                    trace.accept("Ошибка хода — " + e.getClass().getSimpleName());
                    out.println("Бот > Не удалось обработать этот ход. Проверь доступ к DeepSeek и повтори реплику.");
                }
            }
        }
        out.println("Спор закончен.");
    }

    private static String environment(String name, String fallback) {
        String value = System.getenv(name);
        return value == null || value.isBlank() ? fallback : value.strip();
    }

    private static String printable(String text) {
        return TERMINAL_CONTROLS.matcher(text).replaceAll("");
    }

    private static final class Trace implements Consumer<String> {
        private final PrintWriter err;
        private boolean enabled;

        Trace(PrintWriter err) {
            this.err = err;
        }

        void toggle(PrintWriter out) {
            enabled = !enabled;
            out.println(enabled ? "Этапы проверки видны." : "Этапы проверки скрыты.");
        }

        @Override
        public void accept(String message) {
            if (enabled) {
                err.println("[проверка] " + printable(message));
            }
        }
    }
}
