use dabble::train::{AdvantageEstimator, TrainingError, advantages_for_group};
use dabble_types::{
    Decision, EpisodeEnd, LogProbability, PolicyVersion, Reward, Sample, Trajectory,
};

fn trajectory(
    task: u8,
    version: u64,
    end: EpisodeEnd,
) -> Result<Trajectory<u8, u8>, Box<dyn std::error::Error>> {
    Ok(Trajectory::new(
        vec![Decision {
            observation: task,
            sample: Sample {
                action: 0,
                behavior_log_probability: LogProbability::new(-1.0)?,
                policy_version: PolicyVersion(version),
            },
            reward: Reward::new(1.0)?,
        }],
        end,
    )?)
}

#[test]
fn groups_reject_mixed_tasks_stale_policies_and_incomplete_episodes()
-> Result<(), Box<dyn std::error::Error>> {
    let good = trajectory(3, 7, EpisodeEnd::Completed)?;
    let validate = |other| {
        advantages_for_group(
            &[good.clone(), other],
            PolicyVersion(7),
            AdvantageEstimator::LeaveOneOut,
        )
    };
    assert_eq!(
        validate(trajectory(4, 7, EpisodeEnd::Completed)?),
        Err(TrainingError::MixedTasks)
    );
    assert_eq!(
        validate(trajectory(3, 6, EpisodeEnd::Completed)?),
        Err(TrainingError::PolicyMismatch {
            expected: PolicyVersion(7),
            actual: PolicyVersion(6)
        })
    );
    assert_eq!(
        validate(trajectory(3, 7, EpisodeEnd::StepLimit)?),
        Err(TrainingError::TruncatedTrajectory)
    );
    assert_eq!(validate(good.clone())?, vec![0.0, 0.0]);
    let mut decisions = good.decisions().to_vec();
    let mut stale_step = decisions[0].clone();
    stale_step.sample.policy_version = PolicyVersion(6);
    decisions.push(stale_step);
    assert!(matches!(
        validate(Trajectory::new(decisions, EpisodeEnd::Completed)?),
        Err(TrainingError::PolicyMismatch { .. })
    ));
    Ok(())
}
