use std::num::NonZeroUsize;

use dabble::train::{AdvantageEstimator, ClipRange};
use dabble_agent::rollout;
use dabble_gym::addition::{AdditionEnvironment, AdditionTask};
use dabble_lab::{
    comparison::compare_estimator,
    policy::TabularPolicy,
    training::{ExperimentConfig, train_addition},
};
use dabble_types::{
    Decision, EpisodeEnd, LogProbability, PolicyVersion, Reward, Sample, Trajectory,
};

#[test]
fn exact_enumeration_recovers_the_policy_gradient_and_centering_bias()
-> Result<(), Box<dyn std::error::Error>> {
    for estimator in [
        AdvantageEstimator::Reinforce,
        AdvantageEstimator::LeaveOneOut,
    ] {
        let comparison = compare_estimator(estimator)?;
        assert!(comparison.bias_norm < 1e-14);
        assert!(comparison.variance > 0.0);
    }
    let centered = compare_estimator(AdvantageEstimator::GroupCentered)?;
    for (actual, exact) in centered
        .expected_gradient
        .into_iter()
        .zip(centered.true_gradient)
    {
        assert!((actual - exact * 2.0 / 3.0).abs() < 1e-14);
    }
    let grpo = compare_estimator(AdvantageEstimator::Grpo { epsilon: 1e-8 })?;
    assert!(grpo.bias_norm > 0.01);
    assert!(grpo.variance.is_finite() && grpo.variance > 0.0);
    Ok(())
}

#[test]
fn reward_driven_updates_improve_the_finite_training_policy()
-> Result<(), Box<dyn std::error::Error>> {
    let result = train_addition(ExperimentConfig {
        seed: 7,
        updates: NonZeroUsize::try_from(300)?,
        group_size: NonZeroUsize::try_from(8)?,
        learning_rate: 10.0,
        estimator: AdvantageEstimator::Grpo { epsilon: 1e-8 },
    })?;
    assert!((result.initial_expected_reward - 0.1).abs() < 1e-14);
    assert!(
        result.final_expected_reward > 0.9,
        "{}",
        result.final_expected_reward
    );
    assert_eq!(result.policy_updates, 300);
    assert_eq!(result.sampled_actions, 240_000);
    Ok(())
}

#[test]
fn failed_updates_do_not_partially_change_parameters_or_policy_version()
-> Result<(), Box<dyn std::error::Error>> {
    let mut policy = TabularPolicy::new(3);
    let task = AdditionTask::new(2, 3)?;
    let before = policy.probabilities(task);
    let mut environment = AdditionEnvironment::new(task);
    let good = rollout(&mut environment, &mut policy, NonZeroUsize::MIN)?;
    let stale = Trajectory::new(
        vec![Decision {
            observation: task,
            sample: Sample {
                action: 5,
                behavior_log_probability: LogProbability::new(-2.3)?,
                policy_version: PolicyVersion(8),
            },
            reward: Reward::new(1.0)?,
        }],
        EpisodeEnd::Completed,
    )?;
    let groups = vec![vec![good.clone(), good.clone()], vec![good, stale]];
    assert!(
        policy
            .update(
                &groups,
                AdvantageEstimator::LeaveOneOut,
                1.0,
                ClipRange::new(0.2)?
            )
            .is_err()
    );
    assert_eq!(policy.probabilities(task), before);
    assert_eq!(policy.version(), PolicyVersion(0));
    Ok(())
}
