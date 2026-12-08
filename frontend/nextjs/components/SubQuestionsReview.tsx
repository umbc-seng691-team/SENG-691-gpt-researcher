import React, { useEffect, useState } from "react";

export interface SubQuestionReviewRequest {
  request_id: string;
  stage: string;
  parent_query: string;
  questions: string[] | { query: string; researchGoal: string }[];
}

interface SubQuestionsReviewProps {
  request: SubQuestionReviewRequest;
  onSubmit: (questions: string[] | { query: string; researchGoal: string }[]) => void;
}

const stageLabels: Record<string, string> = {
  research_plan: "Initial research questions",
  search_queries: "Search queries for this research level",
  follow_up_questions: "Follow-up questions for the next research level",
  research_sub_questions: "Research sub-questions for this branch",
  expanded_search_queries: "Expanded search queries for this branch",
};

export default function SubQuestionsReview({ request, onSubmit }: SubQuestionsReviewProps) {
  const [questions, setQuestions] = useState(request.questions);
  const isSearchQuery = request.questions.length > 0 && typeof request.questions[0] !== "string";

  useEffect(() => {
    setQuestions(request.questions);
  }, [request]);

  const updateTextQuestion = (index: number, value: string) => {
    setQuestions((current) => current.map((question, itemIndex) => itemIndex === index ? value : question) as typeof questions);
  };

  const updateSearchQuery = (index: number, field: "query" | "researchGoal", value: string) => {
    setQuestions((current) => current.map((question, itemIndex) => {
      if (itemIndex !== index || typeof question === "string") return question;
      return { ...question, [field]: value };
    }) as typeof questions);
  };

  const addQuestion = () => {
    setQuestions((current) => isSearchQuery
      ? [...current, { query: "", researchGoal: "" }] as typeof questions
      : [...current, ""] as typeof questions);
  };

  const removeQuestion = (index: number) => {
    setQuestions((current) => {
      const updated = current.slice();
      updated.splice(index, 1);
      return updated;
    });
  };

  const title = stageLabels[request.stage] || "Review generated questions";

  return (
    <div className="fixed inset-0 z-[100] flex items-center justify-center bg-black/60 p-4" role="dialog" aria-modal="true" aria-labelledby="sub-question-review-title">
      <section className="max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-xl bg-white p-6 text-gray-900 shadow-2xl dark:bg-gray-900 dark:text-gray-100">
        <h2 id="sub-question-review-title" className="text-xl font-semibold">Review generated questions</h2>
        <p className="mt-2 text-sm text-gray-600 dark:text-gray-300">Research is paused. Edit, add, or remove questions before continuing.</p>
        <p className="mt-4 rounded-lg bg-gray-100 p-3 text-sm dark:bg-gray-800"><strong>{title}</strong><br />{request.parent_query}</p>

        <div className="mt-4 space-y-3">
          {questions.map((question, index) => (
            <div key={index} className="rounded-lg border border-gray-200 p-3 dark:border-gray-700">
              {typeof question === "string" ? (
                <textarea
                  aria-label={`Question ${index + 1}`}
                  className="min-h-20 w-full resize-y rounded-md border border-gray-300 bg-transparent p-2 dark:border-gray-600"
                  value={question}
                  onChange={(event) => updateTextQuestion(index, event.target.value)}
                />
              ) : (
                <div className="space-y-2">
                  <input
                    aria-label={`Search query ${index + 1}`}
                    className="w-full rounded-md border border-gray-300 bg-transparent p-2 dark:border-gray-600"
                    placeholder="Search query"
                    value={question.query}
                    onChange={(event) => updateSearchQuery(index, "query", event.target.value)}
                  />
                  <textarea
                    aria-label={`Research goal ${index + 1}`}
                    className="min-h-16 w-full resize-y rounded-md border border-gray-300 bg-transparent p-2 dark:border-gray-600"
                    placeholder="Research goal"
                    value={question.researchGoal}
                    onChange={(event) => updateSearchQuery(index, "researchGoal", event.target.value)}
                  />
                </div>
              )}
              <button type="button" className="mt-2 text-sm text-red-600 hover:underline" onClick={() => removeQuestion(index)}>
                Remove
              </button>
            </div>
          ))}
        </div>

        <div className="mt-5 flex flex-wrap justify-between gap-3">
          <button type="button" className="rounded-md border border-gray-300 px-4 py-2 hover:bg-gray-100 dark:border-gray-600 dark:hover:bg-gray-800" onClick={addQuestion}>
            Add question
          </button>
          <button type="button" className="rounded-md bg-blue-600 px-5 py-2 font-medium text-white hover:bg-blue-700" onClick={() => onSubmit(questions)}>
            Continue research
          </button>
        </div>
      </section>
    </div>
  );
}
