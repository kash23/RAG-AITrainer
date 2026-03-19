using Microsoft.SemanticKernel;
using Microsoft.SemanticKernel.ChatCompletion;
using Microsoft.SemanticKernel.Connectors.OpenAI;

// ── 1. Build kernel ───────────────────────────────────────────
var builder = Kernel.CreateBuilder();
#pragma warning disable SKEXP0010
builder.AddOpenAIChatCompletion(
    modelId: "llama-3.3-70b-versatile",
    apiKey: " ",
    endpoint: new Uri("https://api.groq.com/openai/v1")
);
#pragma warning restore SKEXP0010
var kernel = builder.Build();
var chat = kernel.GetRequiredService<IChatCompletionService>();

// ── 2. Load all knowledge files + training log ────────────────
var knowledgeFolder = "knowledge";
var logFilePath = Path.Combine("logs", "training_log.txt");
var allChunks = new List<string>();

foreach (var file in Directory.GetFiles(knowledgeFolder, "*.txt"))
{
    var text = await File.ReadAllTextAsync(file);
    var chunks = text
        .Split(new[] { "\r\n\r\n", "\n\n" }, StringSplitOptions.RemoveEmptyEntries)
        .Where(c => c.Trim().Length > 20)
        .Select(c => $"[{Path.GetFileNameWithoutExtension(file)}]\n{c.Trim()}");
    allChunks.AddRange(chunks);
}

if (File.Exists(logFilePath))
{
    var logText = await File.ReadAllTextAsync(logFilePath);
    var logChunks = logText
        .Split(new[] { "\r\n---\r\n", "\n---\n" }, StringSplitOptions.RemoveEmptyEntries)
        .Where(c => c.Trim().Length > 20)
        .Select(c => $"[training_log]\n{c.Trim()}");
    allChunks.AddRange(logChunks);
}

Console.WriteLine($"Loaded {allChunks.Count} chunks from knowledge base");
Console.WriteLine("Your calisthenics coach is ready.");
Console.WriteLine("Commands: 'show log' | 'exit'\n");

// ── 3. TF-IDF retrieval ───────────────────────────────────────
static string GetContext(string question, List<string> chunks, int topK = 4)
{
    // Stopwords — ignored during scoring
    var stopwords = new HashSet<string>
    {
        "i", "am", "is", "are", "the", "a", "an", "to", "do",
        "my", "me", "we", "it", "in", "on", "of", "for", "and",
        "or", "at", "be", "was", "can", "with", "that", "this",
        "have", "has", "had", "not", "but", "so", "if", "how",
        "what", "why", "when", "will", "should", "would", "could"
    };

    var queryWords = question.ToLower()
        .Split(' ', StringSplitOptions.RemoveEmptyEntries)
        .Where(w => !stopwords.Contains(w))
        .ToList();

    if (!queryWords.Any())
        return string.Join("\n\n---\n\n", chunks.Take(topK));

    int totalDocs = chunks.Count;

    // IDF — how rare is each query word across all chunks
    var idf = queryWords.ToDictionary(
        w => w,
        w =>
        {
            int docsWithWord = chunks.Count(c => c.ToLower().Contains(w)) + 1;
            return Math.Log((double)totalDocs / docsWithWord) + 1.0;
        }
    );

    var scored = chunks.Select(chunk =>
    {
        var chunkWords = chunk.ToLower()
            .Split(' ', StringSplitOptions.RemoveEmptyEntries);
        int totalWords = Math.Max(chunkWords.Length, 1);

        double score = queryWords.Sum(w =>
        {
            // TF — how often word appears in this chunk (normalized)
            double tf = (double)chunkWords.Count(x => x == w) / totalWords;
            return tf * idf[w];
        });

        return new { Text = chunk, Score = score };
    })
    .Where(x => x.Score > 0)
    .OrderByDescending(x => x.Score)
    .Take(topK)
    .Select(x => x.Text);

    return string.Join("\n\n---\n\n", scored);
}

// ── 4. Log detection ──────────────────────────────────────────
static bool IsLogEntry(string input)
{
    var logKeywords = new[]
    {
        "today i ran", "today i did", "today i workout",
        "today i trained", "today i completed", "i ran",
        "workout done", "session done", "finished my",
        "today i rest", "rest day today"
    };
    return logKeywords.Any(k => input.ToLower().Contains(k));
}

// ── 5. Reload log chunks ──────────────────────────────────────
static async Task ReloadLogChunks(string logFilePath, List<string> allChunks)
{
    if (!File.Exists(logFilePath)) return;
    var logText = await File.ReadAllTextAsync(logFilePath);
    var newLogChunks = logText
        .Split(new[] { "\r\n---\r\n", "\n---\n" }, StringSplitOptions.RemoveEmptyEntries)
        .Where(c => c.Trim().Length > 20)
        .Select(c => $"[training_log]\n{c.Trim()}")
        .ToList();
    allChunks.RemoveAll(c => c.StartsWith("[training_log]"));
    allChunks.AddRange(newLogChunks);
}

// ── 6. Coaching loop ──────────────────────────────────────────
var history = new ChatHistory();
history.AddSystemMessage(
    "You are Akash's personal calisthenics and running coach.\n" +
    "Akash is 26 years old, weighs 84kg, training at Marina Beach Chennai.\n" +
    "He has a history of IT band syndrome, patellofemoral pain, and anterior shin tension.\n" +
    "His muscles adapt faster than his tendons - always prioritize joint health over speed.\n" +
    "Current pull-up baseline: 3 sets of 3 reps.\n" +
    "Target bodyweight: 77kg.\n" +
    "Never recommend more than 10 percent weekly volume increase.\n" +
    "Always use the 80 percent readiness rule before recommending hard training.\n" +
    "Be direct, practical, and specific. No generic advice.\n" +
    "If context does not contain enough information to answer, say so clearly."
);

var settings = new OpenAIPromptExecutionSettings
{
    ToolCallBehavior = ToolCallBehavior.AutoInvokeKernelFunctions
};

while (true)
{
    Console.Write("\nYou: ");
    var input = Console.ReadLine()?.Trim();
    if (string.IsNullOrWhiteSpace(input) || input.ToLower() == "exit") break;

    // ── SHOW LOG ─────────────────────────────────────────────
    if (input.ToLower() is "show log" or "showlog" or "my log"
                        or "show my log" or "last 7 days")
    {
        if (!File.Exists(logFilePath))
        {
            Console.WriteLine("\n📋 No training log found yet. Start logging!");
            continue;
        }

        var logText = await File.ReadAllTextAsync(logFilePath);
        var entries = logText
            .Split(new[] { "\r\n---\r\n", "\n---\n" }, StringSplitOptions.RemoveEmptyEntries)
            .Where(e => e.Trim().Length > 20)
            .Select(e => e.Trim())
            .ToList();

        var cutoff = DateTime.Now.AddDays(-7);
        var recentEntries = entries.Where(e =>
        {
            var dateLine = e.Split('\n')
                .FirstOrDefault(l => l.StartsWith("DATE:"));
            if (dateLine == null) return false;
            var dateStr = dateLine.Replace("DATE:", "").Trim();
            return DateTime.TryParse(dateStr, out var date) && date >= cutoff;
        }).ToList();

        if (!recentEntries.Any())
        {
            Console.WriteLine("\n📋 No entries in the last 7 days.");
            continue;
        }

        Console.WriteLine("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
        Console.WriteLine("         📋 YOUR LAST 7 DAYS");
        Console.WriteLine("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");

        foreach (var entry in recentEntries)
        {
            foreach (var line in entry.Split('\n'))
            {
                if (line.StartsWith("DATE:"))           Console.WriteLine($"📅 {line}");
                else if (line.StartsWith("SESSION:"))   Console.WriteLine($"🏋️  {line}");
                else if (line.StartsWith("EXERCISES:")) Console.WriteLine($"💪 {line}");
                else if (line.StartsWith("ENERGY:"))    Console.WriteLine($"⚡ {line}");
                else if (line.StartsWith("JOINT"))      Console.WriteLine($"🦵 {line}");
                else if (line.StartsWith("NOTES:"))     Console.WriteLine($"📝 {line}");
                else if (line.Trim().Length > 0)        Console.WriteLine($"   {line}");
            }
            Console.WriteLine("\n────────────────────────────────────────\n");
        }

        // Weekly summary
        Console.WriteLine("Generating weekly summary...\n");
        var summaryHistory = new ChatHistory();
        summaryHistory.AddSystemMessage(
            "You are Akash's coach. Analyze his training log for the week.\n" +
            "Give a structured summary in exactly this format:\n\n" +
            "SESSIONS COMPLETED: {count}\n" +
            "TOTAL RUNNING: {total km if any, else None}\n" +
            "STRONGEST SESSION: {which one and why}\n" +
            "CONCERN: {anything to watch - injury, missed sessions, low energy}\n" +
            "FOCUS NEXT WEEK: {one specific thing to prioritize}\n\n" +
            "Be direct. Max 6 lines total."
        );
        summaryHistory.AddUserMessage(
            "Here are my last 7 days:\n\n" +
            string.Join("\n\n", recentEntries)
        );

        var summaryResponse = await chat.GetChatMessageContentAsync(
            summaryHistory, new OpenAIPromptExecutionSettings(), kernel);

        Console.WriteLine("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
        Console.WriteLine("         📊 WEEKLY SUMMARY");
        Console.WriteLine("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");
        Console.WriteLine(summaryResponse.Content);
        Console.WriteLine("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");
        continue;
    }

    // ── LOG ENTRY ─────────────────────────────────────────────
    if (IsLogEntry(input))
    {
        var today = DateTime.Now.ToString("yyyy-MM-dd");
        var parseHistory = new ChatHistory();

        var systemPrompt =
            "You are a fitness log parser.\n" +
            "Convert the user's natural language into a structured training log entry.\n" +
            "Always respond ONLY with this exact format and nothing else:\n\n" +
            "DATE: " + today + "\n" +
            "SESSION: {Running / Push Day / Pull Day / Mobility / Rest}\n" +
            "EXERCISES:\n" +
            "  {exercise name}: {sets}x{reps} or {distance} at {pace}\n" +
            "ENERGY: {extract if mentioned, else write Not mentioned}\n" +
            "JOINT STATUS: {extract any pain or tightness or injury info, else write All good}\n" +
            "NOTES: {anything else mentioned like distractions, conditions, feelings}\n\n" +
            "Today's date is: " + today + "\n" +
            "Be specific. Extract every detail mentioned. Do not add anything not mentioned.";

        parseHistory.AddSystemMessage(systemPrompt);
        parseHistory.AddUserMessage(input);

        var parseResponse = await chat.GetChatMessageContentAsync(
            parseHistory, new OpenAIPromptExecutionSettings(), kernel);
        var structured = parseResponse.Content!;

        Directory.CreateDirectory("logs");
        await File.AppendAllTextAsync(logFilePath, $"\n\n---\n\n{structured}");
        await ReloadLogChunks(logFilePath, allChunks);

        Console.WriteLine("\n✅ Logged! Here's what I saved:\n");
        Console.WriteLine(structured);
        Console.WriteLine();

        // Quick coach tip
        var coachHistory = new ChatHistory();
        coachHistory.AddSystemMessage(
            "You are Akash's personal coach.\n" +
            "He just logged a training session.\n" +
            "Give a SHORT 2-3 line response:\n" +
            "- Acknowledge what he did\n" +
            "- One specific tip or observation based on what he reported\n" +
            "- One thing to watch for next session\n" +
            "Be direct. No fluff."
        );
        coachHistory.AddUserMessage("I just logged this session:\n" + structured);

        var coachResponse = await chat.GetChatMessageContentAsync(
            coachHistory, new OpenAIPromptExecutionSettings(), kernel);

        Console.WriteLine($"Coach: {coachResponse.Content}");
        continue;
    }

    // ── NORMAL Q&A ────────────────────────────────────────────
    var context = GetContext(input, allChunks);
    history.AddUserMessage(
        "[Relevant context from knowledge base]\n" + context +
        "\n\n[My question]\n" + input
    );

    if (history.Count > 22)
    {
        var systemMsg = history.First();
        var recent = history.TakeLast(10).ToList();
        history.Clear();
        history.Add(systemMsg);
        recent.ForEach(m => history.Add(m));
    }

    var response = await chat.GetChatMessageContentAsync(history, settings, kernel);
    history.AddAssistantMessage(response.Content!);

    Console.WriteLine($"\nCoach: {response.Content}");
}