

% ============================================================
\section{Group Members}
% ============================================================


\begin{table}[h]
\centering
\begin{tabular}{lll}
\toprule
\textbf{Name} & \textbf{Student ID} & \textbf{Email} \\
\midrule
Ruixin Gu   & 3036807210 & u3680721@connect.hku.hk \\
Zihan Miao  & 3036864270   & u3686427@connect.hku.hk \\
Jinyan Shen & 3036863305 & u3686330@connect.hku.hk \\
\bottomrule
\end{tabular}
\end{table}

% ============================================================
\section{Project Objective}
% ============================================================

Our project aims to develop an end-to-end \textbf{Adaptive Data Analysis Agent} that enables analysts to obtain reliable answers to natural-language queries over tabular data through dynamic tool selection, multi-step execution, and result verification.

Specifically, the proposed system investigates whether an agent can improve data analysis performance by combining dynamic tool selection, intermediate-state observation, and result verification. Unlike fixed tool-use workflows, the agent adapts tool choices based on the current task state and observations from previous executions.

The project has four main objectives:

\begin{itemize}
\setlength{\itemsep}{0pt}
\item dynamically select appropriate tools for different data
analysis tasks;
\item execute multi-step data analysis workflows using external
tools;
\item observe and verify intermediate analysis results;
\item detect and correct erroneous results through explicit
verification and adaptive revision.
\end{itemize}

The final goal is to determine whether adaptive tool selection and
result verification improve the \textbf{accuracy, robustness, and
cost-effectiveness} of LLM-based data analysis agents, where
cost-effectiveness is evaluated using tool calls, latency, and token usage.

% ============================================================
\section{Motivation and Challenges}
% ============================================================

\subsection{Motivation}


Research and data analysis agents plan investigations, execute
multi-step analysis, and verify results before producing a final report
\cite{llmbook2026agents}. Such tasks involve preprocessing, computation, statistics, and visualization, where different stages require different operations. Therefore, effective analysis requires \textit{selecting appropriate tools} rather than only generating correct code or queries.


LLM-based agents can perform multi-step tool use, but fixed workflows may fail when requirements change or intermediate results are unexpected. DSBench shows that current data science agents still struggle with realistic tasks, with the best-performing agent solving only 34.12\% of tasks \cite{dsbench2025}.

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


% \paragraph{Dynamic tool selection.}
% The agent must decide which tool to use at each step, and the best
% choice may change as the analysis progresses. A tool that is useful
% early on may become unnecessary, or even misleading, once the data has
% been cleaned or the question has shifted.

% \paragraph{Error propagation.}
% Data analysis is sequential, and an error in an early step can quietly
% propagate to the final answer. This makes it important to detect and
% correct mistakes before they affect later results, rather than only
% checking the final output.

% \paragraph{Result verification.}
% Verification is challenging because the agent may not have access to a
% ground-truth answer. It therefore relies on independently checkable
% signals, such as recomputation, consistency checks, execution status, and
% agreement between alternative analysis methods.

% \paragraph{Adaptation after failure.}
% When verification fails, the agent must decide how to recover: whether
% to retry the same tool with different parameters, switch to another
% tool, or revise an earlier plan. Poor recovery strategies can waste
% steps or lead to repeated failures.

\begin{enumerate}
\setlength{\itemsep}{0pt}
\item \textbf{Dynamic tool selection:}
The agent must select appropriate tools at each step, as the optimal
choice may change with the analysis state.

    \item \textbf{Error propagation:}
    Sequential analysis may cause early errors to propagate to final
    results, requiring timely detection and correction.

    \item \textbf{Result verification:}
    Without ground truth, verification relies on independent checks,
    such as recomputation, consistency validation, and alternative methods.

    \item \textbf{Adaptation after failure:}
    The agent must recover from failed verification by retrying tools,
    changing strategies, or revising previous steps.
\end{enumerate}


% ============================================================
\section{Potential Solutions}
% ============================================================

% We propose an adaptive agent architecture consisting of several
% interacting components.

\subsection{Task Understanding}

Given a data analysis query, the agent identifies task requirements, available data, expected outputs, and potential operations. It maintains an evolving analysis state from task information and previous executions to guide subsequent tool-selection decisions.

\subsection{Dynamic Tool Selection}

The agent maintains a set of available data-analysis tools, including data inspection, Python-based computation, SQL querying, statistical analysis, and visualization tools. At each decision step, the agent identifies candidate tools that may be suitable for the current subtask and selects one based on the current analysis state.

The selection considers several factors, including \textbf{task relevance, expected reliability, estimated execution cost, previous failures, and compatibility with the current analysis state}. Therefore, the agent does not simply follow a predefined tool sequence or select all tools at the beginning of the task. Instead, the selected tool can change as new observations become available.

For example, the agent may initially select a data-inspection tool to understand the dataset, then select a statistical-analysis tool after identifying the relevant variables, and later use a visualization tool if visual inspection is needed. This allows the agent to adapt its tool choices to the evolving requirements of the analysis.

\subsection{Tool Execution and Observation}

After selecting a tool, the agent executes it and receives an observation containing the tool output and execution status. The observation is incorporated into the current analysis state and used to determine the next action.

The agent can therefore continue the analysis, perform additional operations, or revise its strategy when the observed result is unexpected or indicates a problem.

\subsection{Result Verification}

A dedicated verification process is introduced to evaluate intermediate and final results. The agent selects appropriate verification checks based on the task and available evidence.Verification may include:

\begin{itemize}
\setlength{\itemsep}{0pt}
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
(verify) -- node[left,font=\scriptsize] {Unreliable} (revision);

\draw[arrow]
(verify) -- node[right,font=\scriptsize] {Reliable: done} (final);

% A reliable intermediate result: continue with the next step
\draw[arrow]
(verify.north)
to[bend right=12]
node[above,font=\scriptsize] {Reliable: next step}
(select.north);

% Revision loop
\draw[arrow]
(revision.west)
to[bend left=25]
(select.south);

\end{tikzpicture}
\end{center}



The resulting workflow forms a closed loop in which tool selection and subsequent actions are continuously adapted according to observations and verification results.To avoid repeated failures or unbounded tool use, the agent will impose a maximum number of revision attempts before terminating the analysis.


% ============================================================
\section{Experimental Dataset Description and Evaluation Plan}
% ============================================================

\subsection{Experimental Dataset}

Following the task-level evaluation paradigm of DSBench
\cite{dsbench2025}, we evaluate the agent on \textbf{40} verifiable
data-analysis tasks covering data exploration, aggregation, statistical
analysis, visualization, and multi-step reasoning.

\paragraph{Task composition.}
Tasks come from two sources. About 10 tasks are adapted from DSBench to preserve realistic task structures, while the remaining 30 tasks are manually constructed from public tabular datasets to better fit our evaluation setting. The category distribution
is shown in Table~\ref{tab:tasks}.

\begin{table}[h]
\centering
\small
\begin{tabular}{lcc}
\toprule
\textbf{Category} & \textbf{Count} & \textbf{Injected issues} \\
\midrule
Data exploration & 8 & 3 \\
Aggregation & 8 & 2 \\
Trend and root-cause analysis & 8 & 3 \\
Statistical analysis & 8 & 2 \\
Data quality and error recovery & 8 & 8 \\
\midrule
\textbf{Total} & \textbf{40} & \textbf{18} \\
\bottomrule
\end{tabular}
\caption{Task categories, counts, and number of tasks with injected
issues. About 45\% of tasks contain controlled data quality problems.}
\label{tab:tasks}
\end{table}

\paragraph{Controlled issues.}
About 18 tasks (45\%) contain injected issues: missing values,
duplicates, outliers, wrong data types, and incorrect filtering or aggregation assumptions. This lets us evaluate not only final-answer correctness but
also the agent's ability to detect and recover from intermediate errors.
\paragraph{Task format and scoring.}
Each task consists of a dataset, a question, and a ground-truth answer or verifiable conclusion. Numerical answers use 5\% relative tolerance, categorical answers are label-matched, analytical conclusions follow predefined criteria, and visualization tasks are evaluated by chart type, variables, axes, and conclusion support.
\paragraph{Tool-use metadata.}
Each task is annotated with a set of acceptable tools (e.g., inspection,
Python, SQL, statistics, visualization). This annotation supports the
tool-selection metric and is calibrated by manual review of a sample of
tasks.

\paragraph{Repetitions and statistics.}
Because LLM behavior is stochastic and the task set is small, each
system is run \textbf{3 times} per task. We report mean and bootstrap
95\% confidence intervals for all main metrics.


\subsection{Baselines}

To evaluate the effectiveness of the proposed approach, We implement these baselines as progressively simplified configurations of the same agent framework.

\begin{enumerate}
\setlength{\itemsep}{0pt}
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
\cite{kehkashan2026benchmarks}. We evaluate agents from three perspectives: outcome, reliability, and process metrics.

\begin{itemize}


\item \textbf{Outcome-level metrics:}
Task success rate measures the proportion of tasks with correct final
answers, while result accuracy evaluates the numerical or analytical
correctness of the final results compared with ground truth.

\item \textbf{Reliability-level metrics:}
Recovery rate measures how often initially failed trajectories are
corrected after verification and revision. Verification effectiveness
is evaluated using detection rate and false-positive rate, measuring
whether the agent can identify unreliable results without incorrectly
rejecting correct ones.

\item \textbf{Process-level metrics:}
Tool selection appropriateness measures whether the selected tool belongs
to the valid tool set annotated for each task. Efficiency measures the
cost of completing a task using tool calls, execution steps, latency, and
token usage.

\end{itemize}


\subsection{Ablation Study}

The ablation experiments are implemented within the same agent framework
by enabling or disabling different components. We conduct a
\textbf{2$\times$2 ablation} comparing four configurations formed by
fixed/dynamic tool selection and verification/no verification. This
comparison allows us to separately examine the effects of adaptive tool
selection and explicit result verification.

We additionally evaluate the full system with adaptive revision disabled
to study the contribution of the verification--revision loop in
recovering from incorrect intermediate results.

The proposed design involves a trade-off between verification reliability
and analysis efficiency. More verification and revision steps may improve
error detection and recovery, but can increase tool calls, latency, and
token usage. Therefore, we evaluate both correctness and efficiency and
limit the number of revision attempts to avoid unnecessary computation.

% ============================================================
% References
% ============================================================

\bibliographystyle{plain}
\bibliography{references}
\end{document}