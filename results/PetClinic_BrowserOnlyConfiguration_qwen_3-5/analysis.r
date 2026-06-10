library(dplyr)
library(readr)

# Load your merged CSV
df <- read_csv("merged_llm_runs.csv")

# Make sure success and claimed_success are logical
df <- df %>%
  mutate(
    success = as.logical(success),
    claimed_success = as.logical(claimed_success)
  )

# Count how many runs succeeded per configuration & testID
success_summary <- df %>%
  group_by(configuration, testID) %>%
  summarise(
    total_runs = n(),
    successes = sum(success),
    claimed_successes = sum(claimed_success),
    .groups = "drop"
  ) %>%
  mutate(
    success_rate = successes / total_runs,
    claimed_success_rate = claimed_successes / total_runs
  )

print(success_summary)



conf_matrix <- df %>%
  group_by(configuration) %>%
  summarise(
    TP = sum(success & claimed_success),
    TN = sum(!success & !claimed_success),
    FP = sum(!success & claimed_success),
    FN = sum(success & !claimed_success),
    .groups = "drop"
  ) %>%
  mutate(
    TPR = TP / (TP + FN),
    TNR = TN / (TN + FP),
    FPR = FP / (FP + TN),
    FNR = FN / (FN + TP)
  )

print(conf_matrix)


# Runs where claimed_success differs from actual
misreports <- df %>%
  filter(success != claimed_success) %>%
  select(configuration, testID, model, timestamp, success, claimed_success, comment)

print(misreports)


overall_performance <- df %>%
  group_by(configuration) %>%
  summarise(
    total_runs = n(),
    total_success = sum(success),
    total_claimed_success = sum(claimed_success),
    avg_iterations = mean(iterations),
    avg_browser_steps = mean(browser_steps),
    avg_elapsed_time_s = mean(elapsed_time_s),
    avg_num_tool_calls = mean(num_tool_calls),
    avg_num_actions = mean(num_actions),
    avg_sum_prompt_tokens = mean(sum_prompt_tokens),
    avg_sum_completion_tokens = mean(sum_completion_tokens),
    avg_sum_total_tokens = mean(sum_total_tokens),
    .groups = "drop"
  ) %>%
  mutate(
    overall_success_rate = total_success / total_runs,
    overall_claimed_success_rate = total_claimed_success / total_runs
  )

print(overall_performance)


# Compute TP, TN, FP, FN per configuration and testID
conf_test_summary <- df %>%
  group_by(testID, configuration) %>%
  summarise(
    TP = sum(success & claimed_success),
    TN = sum(!success & !claimed_success),
    FP = sum(!success & claimed_success),
    FN = sum(success & !claimed_success),
    total_runs = n(),
    .groups = "drop"
  ) %>%
  mutate(
    TPR = TP / (TP + FN),
    TNR = TN / (TN + FP),
    FPR = FP / (FP + TN),
    FNR = FN / (FN + TP),
    success_rate = (TP + FN) / total_runs   # fraction of runs that were actually successful
  )

print(conf_test_summary, n=100)

best_config_per_test <- conf_test_summary %>%
  group_by(testID) %>%
  filter(success_rate == max(success_rate, na.rm = TRUE)) %>%
  arrange(testID)

print(best_config_per_test, n=100)

library(ggplot2)

# Success rates per configuration per test
ggplot(success_summary, aes(x = configuration, y = success_rate, fill = testID)) +
  geom_col(position = "dodge") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  labs(y = "Actual Success Rate", x = "Configuration")

# Confusion summary per configuration
ggplot(conf_matrix, aes(x = configuration, y = TPR)) +
  geom_col(fill = "steelblue") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  labs(y = "True Positive Rate", x = "Configuration")




