\section{Project Objective}
% ============================================================

Our project aims to develop an \textbf{Adaptive Data Analysis Agent}
that can dynamically select appropriate tools according to the
requirements of a data analysis task, execute multi-step analysis
procedures, and verify the correctness and reliability of the generated
results.

Specifically, the proposed system will investigate whether an agent can
improve its data analysis performance by combining \textbf{dynamic tool
selection}, \textbf{self-observation}, and \textbf{result verification}.
Rather than following a fixed tool-use workflow, the agent will determine
which tool should be used at each stage based on the current task state
and observations obtained from previous tool executions.

The project has four main objectives:

\begin{itemize}
\item dynamically select appropriate tools for different data
analysis tasks;
\item execute multi-step data analysis workflows using external
tools;
\item monitor and evaluate intermediate analysis results;
\item detect and correct erroneous results through explicit
verification and adaptive revision.
\end{itemize}

The final goal is to determine whether adaptive tool selection and result
verification can improve the \textbf{accuracy, robustness, and
efficiency} of LLM-based data analysis agents compared with simpler
tool-use strategies.


% ============================================================
\section{Motivation and Challenges}
% ============================================================

\subsection{Motivation}


Research and data analysis agents plan investigations, execute
multi-step analysis, and verify results before producing a final report
\cite{llmbook2026agents}. Data analysis requires diverse operations such
as preprocessing, numerical computation, statistical analysis, and
visualization, and different operations are best served by different
tools. Effective analysis therefore requires not only correct code or
queries, but also deciding \emph{which} tool to use at \emph{each} stage.

LLM-based agents can call external tools and perform multi-step tasks,
but many still rely on predefined workflows or simple tool-selection
rules, which fail when tasks are ambiguous, when intermediate results
are unexpected, or when the chosen tool is inappropriate. This is
especially visible in data analysis: recent benchmarks show that even
the strongest data science agents solve only about one third of
realistic tasks \cite{dsbench2025}.

A second issue is \emph{result reliability}. An LLM agent may produce a
plausible analysis containing numerical or logical errors, and these
errors can propagate to the final answer. Existing evaluations also
focus mainly on the final answer and overlook the tool-use trajectory,
such as whether tools are selected, parameterized, and ordered correctly
\cite{he2026trajectbench}. Recent surveys further argue that agent
evaluation should go beyond task success and also consider cost,
reliability, and robustness \cite{kehkashan2026benchmarks}.

Motivated by these observations, we propose an adaptive data analysis
agent that continuously observes the analysis state, verifies
intermediate and final results, and revises its plan when verification
fails. This allows us to study whether \emph{dynamic tool selection} and
\emph{result verification} improve the accuracy, robustness, and
efficiency of LLM-based data analysis agents.


\subsection{Challenges}


\paragraph{Dynamic tool selection.}
The agent must decide which tool to use at each step, and the best
choice may change as the analysis progresses. A tool that is useful
early on may become unnecessary, or even misleading, once the data has
been cleaned or the question has shifted.

\paragraph{Error propagation.}
Data analysis is sequential, and an error in an early step can quietly
propagate to the final answer. This makes it important to detect and
correct mistakes before they affect later results, rather than only
checking the final output.

\paragraph{Result verification.}
Verification is not straightforward. The agent needs to check whether an
intermediate or final result is correct, often without access to a
ground-truth answer, by recomputing values, checking consistency across
steps, or comparing alternative analysis paths.

\paragraph{Adaptation after failure.}
When verification fails, the agent must decide how to recover: whether
to retry the same tool with different parameters, switch to another
tool, or revise an earlier plan. Poor recovery strategies can waste
steps or lead to repeated failures.e analysis process, such as reducing errors or unnecessary tool calls.


% ============================================================
\section{Potential Solutions}
% ============================================================

% We propose an adaptive agent architecture consisting of several
% interacting components.

\subsection{Task Understanding}

Given a data analysis query, the agent first identifies the task requirements, available data, expected output, and potentially necessary analysis operations. The agent maintains an evolving analysis state containing relevant information from the task and previous tool executions. This state is updated as the analysis progresses and is used to guide subsequent tool-selection decisions.

\subsection{Dynamic Tool Selection}

The agent maintains a set of available data-analysis tools, including tools for data inspection, numerical computation, statistical analysis, and visualization. At each decision step, the agent identifies candidate tools that may be suitable for the current subtask and selects one based on the current analysis state.

The selection considers several factors, including \textbf{task relevance, expected reliability, estimated execution cost, previous failures, and compatibility with the current analysis state}. Therefore, the agent does not simply follow a predefined tool sequence or select all tools at the beginning of the task. Instead, the selected tool can change as new observations become available.

For example, the agent may initially select a data-inspection tool to understand the dataset, then select a statistical-analysis tool after identifying the relevant variables, and later use a visualization tool if visual inspection is needed. This allows the agent to adapt its tool choices to the evolving requirements of the analysis.

\subsection{Tool Execution and Observation}

After selecting a tool, the agent executes it and receives an observation containing the tool output and execution status. The observation is incorporated into the current analysis state and used to determine the next action.

The agent can therefore continue the analysis, perform additional operations, or revise its strategy when the observed result is unexpected or indicates a problem.

\subsection{Result Verification}

A dedicated verification process is introduced to evaluate intermediate and final results. Depending on the task, verification may include:

\begin{itemize}
\item recomputing numerical results using an independent procedure;
\item checking consistency between intermediate and final results;
\item validating results against known constraints or properties;
\item comparing outputs obtained using alternative tools or methods;
\item detecting execution failures or suspicious outputs.
\end{itemize}

If a result fails verification, the agent can return to an earlier stage and select a different tool or analysis strategy.

\subsection{Adaptive Revision}

If verification indicates that the analysis is unreliable, the agent revises its strategy rather than directly returning the result. Depending on the failure, it may retry a tool with different parameters, select an alternative tool, or revisit an earlier analysis step.

\begin{center}
\begin{tikzpicture}[
node distance=4mm and 3mm,
box/.style={
rectangle,
rounded corners,
draw=black!70,
fill=blue!5,
minimum height=7mm,
minimum width=17mm,
align=center,
font=\scriptsize
},
arrow/.style={
-{Latex[length=1.8mm]},
thick,
draw=black!70
}
]

% Main workflow
\node[box] (task) {Task};
\node[box, right=of task] (understand) {Task\Understanding};
\node[box, right=of understand] (select) {Dynamic\Tool Selection};
\node[box, right=of select] (execute) {Tool\Execution};
\node[box, right=of execute] (observation) {Observation};
\node[box, right=of observation] (verify) {Verification};

% Outcomes
\node[box, below left=8mm and 7mm of verify] (revision) {Adaptive\Revision};
\node[box, below right=8mm and 7mm of verify] (final) {Final\Answer};

% Main workflow arrows
\draw[arrow] (task) -- (understand);
\draw[arrow] (understand) -- (select);
\draw[arrow] (select) -- (execute);
\draw[arrow] (execute) -- (observation);
\draw[arrow] (observation) -- (verify);

% Verification branches
\draw[arrow]
(verify) -- node[left,font=\scriptsize] {FAIL} (revision);

\draw[arrow]
(verify) -- node[right,font=\scriptsize] {PASS} (final);

% Revision loop
\draw[arrow]
(revision.west)
to[bend left=25]
(select.south);

\end{tikzpicture}
\end{center}



The resulting workflow forms a closed loop in which tool selection and subsequent actions are continuously adapted according to observations and verification results.


% ============================================================
\section{Experimental Dataset Description and Evaluation Plan}
% ============================================================

\subsection{Experimental Dataset}

Following the task-level evaluation paradigm of DSBench
\cite{dsbench2025}, we will evaluate the agent on a collection of
verifiable data-analysis tasks covering data exploration, aggregation,
statistical analysis, visualization, and multi-step reasoning.

We will use a subset of existing benchmark tasks together with
self-constructed tasks based on public tabular datasets. The
self-constructed tasks will include controlled issues such as missing
values, duplicates, outliers, and incorrect intermediate assumptions.
These controlled settings allow us to evaluate not only final-answer
correctness, but also the agent's ability to detect and recover from
intermediate errors.

Tasks will be selected to ensure objectively verifiable results and
diverse tool-use requirements. In particular, the task set will include
tasks that can be solved using different combinations of data
inspection, numerical computation, statistical analysis, and
visualization tools. This allows us to evaluate whether the agent can
select appropriate tools according to the current analysis state rather
than following a fixed tool sequence.

Each task will consist of a dataset, a user question, and a
ground-truth answer or analytical conclusion that can be objectively
verified. The final task set will be determined during implementation
and preliminary experiments, while maintaining coverage of different
analysis types, tool-use requirements, and error conditions.

\subsection{Baselines}

To evaluate the effectiveness of the proposed approach, we will compare
it with several baselines:

\begin{enumerate}
\item \textbf{LLM without external tools:} the model directly
generates answers without executing external data-analysis tools.

\item \textbf{Fixed tool-use agent:} the agent uses external tools
according to a predefined tool-selection policy and does not adapt
its tool choices based on intermediate observations.

\item \textbf{Dynamic tool-use agent without verification:} the
agent dynamically selects tools based on the current analysis state
and intermediate observations, but does not explicitly verify
intermediate or final results.

\item \textbf{Proposed adaptive agent:} the agent dynamically
selects tools, incorporates observations into an evolving analysis
state, verifies intermediate and final results, and revises its
strategy when verification indicates a potential error.

\end{enumerate}

\subsection{Evaluation Metrics}

Recent surveys argue that task success alone is insufficient and that
cost, reliability, and robustness should also be measured
\cite{kehkashan2026benchmarks}. We therefore evaluate the agents using
both outcome-level and process-level metrics.

\begin{itemize}
\item \textbf{Task success rate:} the proportion of tasks for which
the agent produces a correct final answer.

\item \textbf{Result accuracy:} the numerical or analytical
accuracy of the final result compared with the ground truth.

\item \textbf{Tool selection appropriateness:} whether the selected
tool is suitable for the current subtask given the current analysis
state. This metric does not assume that there is only one correct
tool, since multiple tools may provide valid solutions.

\item \textbf{Recovery rate:} the proportion of initially failed or
incorrect analysis trajectories that are successfully corrected
through verification and adaptive revision.

\item \textbf{Efficiency:} the computational and interaction cost
of completing a task, measured using tool calls, reasoning steps,
latency, and token usage.

\item \textbf{Verification effectiveness:} the proportion of
incorrect intermediate or final results that are correctly detected
by the verification process.

\end{itemize}

Task success rate, result accuracy, and recovery rate will serve as the
primary evaluation measures, while tool selection appropriateness,
efficiency, and verification effectiveness will provide additional
process-level analysis.

\subsection{Ablation Study}

Beyond the four baselines, we will conduct a
\textbf{2$\times$2 ablation} crossing \emph{fixed vs.\ dynamic tool
selection} with \emph{verification vs.\ no verification}. This
comparison allows us to separately examine the effects of adaptive tool
selection and explicit result verification.

We will additionally evaluate the full system with adaptive revision
disabled. Comparing this setting with the complete system will provide
evidence about the role of the verification--revision loop in
recovering from incorrect intermediate results.
