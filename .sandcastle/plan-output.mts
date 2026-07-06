import * as Schema from 'effect/Schema';

const positiveInteger = Schema.Number.pipe(Schema.int(), Schema.positive());

const plannedIssueSchema = Schema.Struct({
  number: positiveInteger,
  title: Schema.String,
  branch: Schema.NonEmptyString,
});

export const planSchema = Schema.standardSchemaV1(
  Schema.Struct({
    issues: Schema.Array(plannedIssueSchema),
  }),
);

export type PlannedIssue = Schema.Schema.Type<typeof plannedIssueSchema>;
